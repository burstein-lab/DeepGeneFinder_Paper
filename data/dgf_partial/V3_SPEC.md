# v3 partial-gene post-processing: frozen specification (C++ port contract)

Status: frozen 2026-10-03 (phase Spec). The executable form is `code/dgf_partial/v3ref.py` (pure numpy/stdlib); where
this text and `v3ref.py` disagree, `v3ref.py` wins and the text is a bug. Assets and their binary format: `FORMAT.md`
(this directory). Numbers: section 13. The parity tool (`parity.py`), the dump writer (`dumpio.py`) and the notes
(`NOTES_SPEC.md`) named below belong to the C++ porting study and are not distributed.

Notation. Contig of length `n`, upper-cased bytes `s[0..n)`. Forward coordinates are 0-based half-open `[lo, hi)`.
Strand `st` in {+1, -1}. The *oriented* sequence `o(+1) = s`, `o(-1) = revcomp(s)`; oriented position `p` on strand -1
corresponds to forward position `n-1-p`. A forward interval `[lo, hi)` on strand -1 is the oriented interval
`[n-hi, n-lo)`. "Codon at p" = `o[p..p+3)`. All integer arithmetic is exact; "double" = IEEE float64, "float" = float32.

---------------------------------------------------------------------------------------------------------------------

## 1. Scope and where v3 sits in the engine

v3 is a per-contig post-processing step after network scoring, replacing the engine's per-contig
"WIS -> length threshold" for the contig when it is enabled:

```
ORF finder (complete candidates)  +
3'-open candidate enumeration (new)+-> network (base model) raw scores -> per-key argmax -+-> C rows  (complete, best start per (strand, stop))
                                   +                                                     +-> P3 rows (3'-open, best start per (strand, frame-aligned 3' edge))
[optional GBM re-ranker on long contigs: rewrites C scores -> engine's own final complete calls]
v3(contig, C(raw), P3(raw), [engine complete calls]) -> final calls (complete + 5'/3'/both-open partials)
```

Requirements on the engine state v3 consumes:
- The model is the bundle's `base_model` (the released **lean_cl1_edge**: `lean_cl1_edge/v3_bundle.json`). The
  bundle is fitted to its raw scores; any other model needs a refit.
- Length-conditional thresholds ON with the base bins `length_threshold_bins` of the sidecar, which must equal
  `v3_bundle.json:length_thresholds` (the port should refuse v3, or warn
  loudly, if they differ). WIS ON, budget 60, cross-strand, weight `score x length`; `keep_argmax_with_wis` ON.
  These are the engine defaults.
- **C** = ALL per-(strand, biological stop) argmax survivors of the complete candidates of this contig, including
  those below threshold (under the length-conditional gate the engine's score gate is 0, so this is what the engine
  already has before WIS). Scores are the RAW network scores (float32 softmax probability of class 1), never the
  re-ranked ones. Biological stop = `stop` on +, `start` on -.
- **P3** = 3'-open rows (section 2), raw scores.
- `keep0` = the engine's v0 WIS keep-mask over C (the existing `apply_wis` on C with raw scores).

## 2. 3'-open candidates and P3 rows (new candidate type; not produced by the current ORF finder)

Reference: `code/dgf_partial/dgf_raw.py:open3_cands` and `score_many`.

For each strand st (+1, -1) and frame f in {0,1,2}: let `E = n - ((n - f) mod 3)` (frame-aligned oriented 3' end).
Scan `p = E-3, E-6, ...` while `p >= f`: stop at the first codon in the stop set (section 9); for every codon in the
start set with `E - p >= MINLEN (90)` emit candidate oriented `[p, E)`, i.e. forward `(p, E, +1)` or
`(n-E, n-p, -1)`. No N filter, no max length. Each candidate is scored by the network exactly like a complete ORF
with these coordinates (same context windows / codon-GC/log-length features computed from `(start, stop)` - the
stop coordinate is simply the frame-aligned edge; for the cl1 architecture only the upstream/start towers and the 4 features are
used). Keep the best start per key `(strand, frame-aligned 3' edge)` (forward: `stop` on +, `start` on -) by max raw
score; ties = the engine's existing argmax tie rule (parity is on post-argmax rows). At most one P3 row per
(strand, frame): <= 6 per contig. P3 rows never enter v0 (they do not change the engine output unless v3 emits them).

Row arrays: `C[i] = (start, stop, strand, score)`, `P3[k] = (start, edge, strand, score)`, forward coordinates.
Row ORDER matters only for exact WIS ties and output order (section 8). Recommended canonical order for the port
(deterministic across pipeline counts): C sorted by (stop, start, strand), P3 by (strand desc, edge). The dump
records whatever order the port used; `parity.py` replays it.

## 3. Contig preprocessing

- `s = upper(seq)`. No other normalisation: N, IUPAC codes, U, '-' are kept as is. Such a byte is never part of a
  start or stop codon, and every hexamer covering it is invalid. Codon membership is an exact 3-byte compare against
  the start/stop sets (so `U` is NOT read as `T`, unlike the ORF finder's 2-bit LUT -- irrelevant on real data).
- `revcomp`: A<->T, C<->G, any other byte unchanged, then reversed. Length preserved.
- `gc_frag = (#G + #C) / max(1, n)` (double; n counts every byte).
- Hexamer table row `tab = q[g*]` (FORMAT.md). Hexamer track per strand: for oriented positions
  `p in [0, n-5)`: id of `o[p..p+6)`, invalid if any byte is not A/C/G/T. If `n < 6` the track is empty.
- `meanLLR(st, lo, hi)`: positions `P = {lo, lo+3, lo+6, ...} & {p : p + 6 <= hi and p < n-5}`; over the VALID
  hexamers in P: `cnt`, `S = sum tab[id]` (int64); result `((double)S / (double)cnt) * 2^-24`, or `0.0` if `cnt == 0` or P
  empty. (`lo` is never negative in v3.)
- `llr6(st, lo, hi)` for an oriented span `[lo, hi)` of strand st:
  `this = meanLLR(st, lo, hi)`;
  `oth = [meanLLR(st, lo+1, hi), meanLLR(st, lo+2, hi), meanLLR(-st, n-hi, n-lo), meanLLR(-st, n-hi+1, n-lo), meanLLR(-st, n-hi+2, n-lo)]`
  (order fixed).
- `llr block(this, oth)` = `[this, mx, this - mx, rank, mean]` with `mx = max(oth)`,
  `rank = 1 + #{x in oth : x > this}` (as double), `mean = ((((0 + oth0) + oth1) + oth2) + oth3) + oth4) / 5.0`
  (sequential double sum in that order).

## 4. 5'-open groups and the open5 feature vector (16 features)

Groups (`v3ref.open_groups`): for st = +1 then -1, f = 0, 1, 2: scan `p = f, f+3, ...` while `p + 3 <= n` to the first
in-frame stop codon. If none: no group (that frame is fully open; section 6). Else `end = p + 3` (oriented coordinate
after the stop); keep iff `end >= MIN_INSIDE (90)` (note: `end` counts from oriented 0, not from f). Group tuple
`(st, f, end, lo, hi)` with forward extent `(lo, hi) = (f, end)` on +, `(n-end, n-f)` on -. Its stop key
`(st, hi if st == +1 else lo)`. No start codon is required. <= 6 groups, in this order.

Matching row: `i = C row with (strand, biological stop) == the group's stop key` (exists iff the ORF finder found a
start >= 90 bp upstream of that stop within the open stretch), else none.

Features, in this column order (`F5_NAMES`; `olen = end - f`, `reg = o(st)[f .. end-3)` (the stretch without the stop
codon)):

| # | name | definition |
|---|---|---|
| 0 | open_len | `end - f` |
| 1 | frame | `f` |
| 2 | frag_len | `n` |
| 3-7 | llr, llr_max_other, llr_delta, llr_rank, llr_mean_other | llr block of `llr6(st, f, end-3)` |
| 8 | gc_region | `(#G+#C in reg) / max(1, len(reg))` |
| 9 | gc3_region | same over `reg[2], reg[5], ...` (bytes at oriented `f+2, f+5, ... < end-3`) |
| 10 | gc_frag | `gc_frag` |
| 11 | n_starts | number of start codons at oriented `q = end-90, end-93, ...` with `q >= f` |
| 12 | m0_score | `(double) C[i].score` (raw float32 widened), or -0.1 if no matching row |
| 13 | m0_relpos | `(start_o - f) / max(1, olen)` (double division) with `start_o = C[i].start` on +, `n - C[i].stop` on -; -1.0 if no row |
| 14 | m0_comp | max raw score over C rows `j != i` with `min(C[j].stop, hi) - max(C[j].start, lo) >= 60` (any strand); 0.0 if none |
| 15 | m0_p3comp | max raw score over ALL P3 rows with `min(P3[k].edge, hi) - max(P3[k].start, lo) >= 60`; 0.0 if none |

`p5 = open5 GBM probability` (FORMAT.md inference).

## 5. P3 rows: the open3 feature vector (12 features)

For each P3 row `(a, b, st, score)` in P3 order: `start_o = a` (+) / `n - b` (-), `end_o = b` (+) / `n - a` (-),
`f = start_o mod 3`. `fully_open = 1.0` iff no stop codon at oriented `f, f+3, ...` with `p + 3 <= start_o`, else 0.0.
`up_lo`: scan `p = start_o-3, start_o-6, ...` while `p >= 0` to the first stop codon; `up_lo = p + 3` if found, else
`f`. Columns (`F3_NAMES`):

| # | name | definition |
|---|---|---|
| 0 | len | `end_o - start_o` |
| 1 | frag_len | `n` |
| 2 | fully_open | above |
| 3 | start_from_edge | `start_o` (raw oriented coordinate, NOT minus f) |
| 4 | start_from_upstop | `start_o - up_lo` |
| 5 | n_upstream_starts | start codons at oriented `up_lo, up_lo+3, ... < start_o` |
| 6-9 | llr, llr_max_other, llr_delta, llr_rank | first 4 entries of the llr block of `llr6(st, start_o, end_o)` |
| 10 | gc_frag | `gc_frag` |
| 11 | m0_p3score | `(double)` the row's own raw score |

`p3 = open3 GBM probability` per P3 row.

## 6. Fully open frames (both-open candidates) and their 8 features

For st = +1 then -1, f = 0, 1, 2: `end = f + 3*floor((n-f)/3)`; keep iff `end - f >= MINLEN (90)` and NO stop codon at
oriented `f, f+3, ..., end-3`. Frame tuple `(lo, hi, st)` = `(f, end, +1)` or `(n-end, n-f, -1)`. Columns
(`FF_NAMES`): `len = end - f`, `frag_len = n`, then the first 4 llr-block entries of `llr6(st, f, end)`, `gc_frag`,
`p3max` = max raw score of the P3 rows with the same strand and `start_o mod 3 == f`, -0.1 if none.
`pfull = both_open GBM probability`.

## 7. Parameters (`v3_bundle.json:params`, production values)

| param | value | meaning |
|---|---|---|
| tp5 | 0.4 | 5'-open group emitted iff `p5 >= tp5` (and its row, if any, is not already a complete call) |
| s5 | 1.5 | WIS weight of a 5'-partial = `(s5 * p5) * (hi - lo)` |
| dc | 0.0 | extra threshold for 5'-open complete rows (prototype knob; 0 => complete gate == engine v0 gate) |
| tp3 | 0.5 | P3 row emitted iff `p3 >= tp3`; WIS weight `p3 * (hi - lo)` |
| use_p3 | true | false would use the raw P3 score instead of p3 (prototype knob) |
| s53, t53 | 1.0, 0.3 | both-open call iff `pfull >= t53`; WIS weight `(s53 * pfull) * (hi - lo)` |
| lock_min_len | 20000 | complete-call lock on contigs with `n >= lock_min_len` (section 8.4) |

Thresholds compare in double with `>=`. Length thresholds: `thr(len) = length_thresholds[bin(stop - start)]`.

## 8. Calling (v3ref.call_v3)

### 8.1 Complete rows
For each C row i: `emit[i] = (float)score_i >= (float)(thr(len_i) + (open5_i ? dc : 0))` -- a float32 comparison,
exactly the engine's `apply_length_conditional_threshold` (`float score >= float threshold`) when dc = 0.
(`open5_i`: no stop codon at oriented `start_o-3, start_o-6, ... >= 0`; only needed if dc != 0.) WIS weight
`w_i = (double)score_i * (double)(stop_i - start_i)`, `kind_i = c`.

### 8.2 Building the v3 WIS input (order matters)
1. For each 5'-open group g (group order) with matching row i (or none):
   - if i exists and `emit[i]`: skip (strong complete stays complete);
   - else if `p5_g < tp5`: skip (row i, if any, stays in WIS unchanged, as a silent non-emitted row);
   - else (`changed = true`): if i exists, REPLACE row i in place: `(start, stop) := (lo, hi)`,
     `w := (s5 * p5) * (hi - lo)`, `kind := p5`, `emit := true`; otherwise APPEND a new row `(lo, hi, st)`, same weight.
2. For each P3 row k (P3 order) with `p3_k >= tp3`: append `(start, edge, st)`, `w = p3_k * (edge - start)`, kind p3,
   emit; `changed = true`. (P3 rows below tp3 are not in WIS at all.)
3. For each fully open frame (frame order) with `pfull >= t53` (only if `s53 > 0`): append `(lo, hi, st)`,
   `w = (s53 * pfull) * (hi - lo)`, kind p53, emit; `changed = true`.

Row index order = C rows (indices 0..|C|-1, replaced in place) then the appended rows in the order above.

### 8.3 WIS and output (free mode, `n < lock_min_len` and not re-ranked)
- If `changed == false`: `keep = keep0` (the engine's v0 mask, reused -> output identical to the engine without v3).
- Else `keep = WIS(rows)`: one group for the whole contig (cross-strand), weights = the double `w` above (NOT
  recomputed from a float score), budget 60, rows sorted by `(hi asc, lo asc)` with a STABLE sort over the row index
  order (numpy lexsort semantics; the engine's existing `apply_wis` uses unstable `std::sort` -- for v3 use
  `std::stable_sort` or add the row index as the last key), then exactly the engine's `wis_dp_one_group` DP
  (`j = upper_bound(g_max, g_min[i] + 60) - 1` clipped to `i-1`; take iff `w_i + dp[j] > dp[i-1]`, strict; backtrack
  from the last index).
- Output = rows with `keep && emit`, in row index order, as `(lo, hi, strand, kind)`.

### 8.4 Complete-call lock (`n >= lock_min_len`, or the contig was re-ranked)
Run 8.1-8.3 identically (raw scores, base thresholds, same WIS) to get the v3 survivors; then
- complete calls := the ENGINE's final complete calls for this contig without v3 (on a re-ranked contig: after
  re-rank, WIS and the GBM bins; otherwise `keep0 && emit` == v0), unchanged and in engine order;
- append each v3 survivor of kind p5 / p3 / p53 (in row index order) whose overlap with EVERY engine complete call is
  `<= 60` bp, overlap = `min(hi_a, hi_b) - max(lo_a, lo_b)` (forward coordinates, any strand); drop the others.
- If the contig has no v3 rows at all, output = the engine complete calls.

Consequence: on contigs >= 20 kb and on every re-ranked contig, v3 never changes, adds or removes a complete call; it
only adds non-conflicting edge partials. On shorter contigs (the metagenome regime) partials compete freely in WIS.

### 8.5 Coexistence with the GBM re-ranker (decision)
- The re-ranker (auto_gbm: contigs >= 100 kb) keeps running as today and decides the complete calls of those contigs.
- v3 features and v3's internal WIS always use the RAW network scores of C and P3 and the BASE length bins. The port
  must therefore keep a copy of the raw C scores before `apply_reranker` overwrites them.
- A re-ranked contig is always processed in lock mode (8.4) with the engine's final complete calls -- regardless of
  lock_min_len (this also covers `auto_gbm = false`, where short contigs are re-ranked too).
- Result: with the re-ranker on, every contig >= 100 kb (and, through lock_min_len, every contig >= 20 kb) has
  complete calls byte-identical to the engine without v3. Verified on the 98 whole genomes (contigs >= 20 kb):
  complete-call set identical to v0, 69 partial calls added (section 13). Without the lock (prototype semantics)
  one complete call changed in 160 contigs.
- Contigs < 20 kb in a whole-genome assembly (small plasmids, draft fragments) are in free mode by design: that is
  where partial genes matter. Set `lock_min_len` = 0 to lock everything (costs ~0.01 P2 F1 on short contigs, see
  section 13) or 100000 to lock only re-ranked contigs.

### 8.6 Output fields per call
`kind` in {c, p5, p3, p53}; coordinates `(lo, hi, strand)` exactly as above (5'-partials start at the frame-aligned
5' edge: `lo = f` on +, `hi = n - f` on -; 3'-partials end at the frame-aligned 3' edge; both-open span the frame).
`score`: c -> the engine's score for that call (raw, or re-ranked on re-ranked contigs); p5 -> p5; p3 -> p3
(raw P3 score if use_p3 = false); p53 -> pfull. `frame` = oriented 5'-end coordinate mod 3 (`lo % 3` on +,
`(n - hi) % 3` on -), i.e. the ORF finder's frame convention.
Writers (proposal, mirrored later in Python `predict`): GFF3 complete lines unchanged; partial lines append
`;partial=XY` (Prodigal convention, forward left/right: + p5 = `10`, + p3 = `01`, - p5 = `01`, - p3 = `10`,
p53 = `11`). TSV/CSV: an extra trailing column `partial` (`00` for complete) only when v3 is enabled. With no partial
call in a file the output is byte-identical to the engine without v3 (only if the extra TSV column is also omitted
when v3 is disabled). Reference writer: `dumpio.py:write_gff`.

## 9. Genetic codes

The prototype hard-codes table 11. The spec uses the RESOLVED table of the contig/file (the engine's
`--genetic-code`, `auto` -> codon-table classifier result): stops `{TAA, TAG, TGA}` for 11, `{TAA, TAG}` for 4 and 25
(TGA is sense, read through). Starts `{ATG, GTG, TTG}` for all three (the engine's ORF finder start set). The stop set
is used everywhere a stop is tested (groups, fully-open test, up_lo scans, open5 flags, 3'-open candidate scan); the
start set for n_starts, n_upstream_starts and the 3'-open candidates. The hexamer table and the GBMs were fitted on
table-11 genomes only: tables 4/25 are supported but NOT validated (no table-4/25 genome in the tuning or test
sets). Other tables: v3 disabled (engine output unchanged).

## 10. Edge cases

- `n < 90`: no groups, no full frames, no P3 rows (all need >= 90 bp) -> v3 == v0 for that contig.
- `n < 6`: empty hexamer tracks; every meanLLR = 0.0.
- Contig with no C rows: `keep0` empty; v3 may still emit partials (free mode) or nothing.
- N runs: no start/stop inside them; hexamers through them are skipped (not counted). A long N run therefore never
  terminates an open stretch.
- Identical intervals in the WIS input (e.g. a P3 row whose start codon is the first codon of a fully open frame and
  the p53 row of that frame; or two rows on opposite strands) are ordered by row index (stable sort).
- Lower-case (soft-masked) input is upper-cased first; the engine's FASTA reader already does.

## 11. Numerical contract (what "bit-exact" means here)

- Raw scores are float32 values; they enter features as `(double)score` and WIS as `(double)score * len`.
- Hexamer means: int64 sums of int32 fixed-point values -> exact, order-free. GC fractions: exact integer counts / n.
  `m0_relpos`: one double division. No log/exp in features.
- GBM: sequential double tree sum + `1/(1+exp(-raw))`. Rows are independent (parallelise over rows).
- With these rules the C++ port must reproduce `v3ref.py` exactly on identical raw rows: same groups / frames, same
  feature values (tolerance 0), probabilities within 1e-12 (exp ulp), identical call lists. The only engine-side
  difference allowed is the v0 WIS tie order (`v0_*` categories in parity.py are reported but not fatal).

## 12. Parity dump (what the C++ port must emit for parity.py)

JSON Lines, optionally gzipped. Line 1 = header, then one object per contig (any subset of contigs, any order):

```
{"format": "dgf-v3-dump", "version": 1, "producer": "<free text>", "bundle_sha256": "<sha256 of v3_bundle.json>",
 "level": 0|1|2, "corpus": "<free text>"}
{"id": "<FASTA id = first header token>", "len": n, "table": 11, "reranked": false,
 "C":  [[start, stop, strand, score], ...],      # RAW scores (float32 widened to double), engine order (pre re-rank)
 "P3": [[start, edge, strand, score], ...],
 "complete": [[lo, hi, strand], ...],            # engine final complete calls WITHOUT v3 (required if reranked)
 "calls": [[lo, hi, strand, "c|p5|p3|p53", score], ...],   # final v3 output, output order
 # level >= 1
 "keep0": [i, ...],                              # indices of C kept by the engine's v0 WIS
 "groups": [[strand, frame, end, lo, hi], ...], "p5": [...], "p3": [...], "full": [[lo, hi, strand], ...], "pfull": [...],
 "lock": bool, "changed": bool,
 # level 2
 "X5": [[16 doubles], ...], "X3": [[12], ...], "XF": [[8], ...]}
```
Numbers must round-trip exactly (nlohmann::json's default double serialisation does; write float32 scores as the
widened double). `parity.py` uses the dump's `keep0` / `complete` (engine v0 state) when present, re-runs the
reference, and diffs groups, frames, features (tol 0), probabilities (tol 1e-12), and the call list (order, coords,
kind). Exit 0 iff no hard mismatch and the bundle sha matches.

## 13. Results of the production bundle (single model, Python reference)

The full tables and commands are in the porting study's `NOTES_SPEC.md` (not distributed).
