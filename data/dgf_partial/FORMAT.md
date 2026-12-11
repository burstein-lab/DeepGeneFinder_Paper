# v3 assets for the C++ port

Produced by the asset exporter of the partial-gene study (not distributed), which also re-verified the tree inference
(`verify_trees.json`). All files are little-endian. The behavioural contract is `V3_SPEC.md` (this directory); the
executable reference is `code/dgf_partial/v3ref.py`.

| file | what |
|---|---|
| `v3_hexamer.bin` | GC-binned in-frame hexamer log-likelihood ratio tables, int32 fixed point |
| `v3_bundle.json` | parameters, length thresholds, constants, codon sets, feature order, the 3 flattened GBMs |
| `verify_trees.json` | sha256 of the bundle; numpy-vs-sklearn inference check on every tuning/community/CAMI feature row |

## `v3_hexamer.bin` (934,368 bytes)

```
offset  type          field
0       char[8]       magic "DGFV3HEX"
8       uint32        version = 1
12      uint32        G = number of GC grid points (57)
16      uint32        H = 4096 (hexamers)
20      int32         scale_log2 = 24
24      float64[G]    grid: contig-GC grid points 0.20, 0.21, ..., 0.76 (exact values of numpy round(arange(.20,.761,.01),2))
24+8G   int32[G][H]   q[g][h] = rint(llr[g][h] * 2^24), row-major (g outer)
```

- Hexamer id `h` (0..4095) = 12-bit code of 6 bases, first base most significant: A=0, C=1, G=2, T=3
  (`h = b0<<10 | b1<<8 | b2<<6 | b3<<4 | b4<<2 | b5`). Same base code as the engine's 2-bit codon LUT.
- `llr[g][h]` = log P(h | coding, codon-aligned) - log P(h | genome background, both strands), +1 smoothed, pooled
  over training genomes with GC within +-0.04 of grid point g (source: the study's GC-binned hexamer tables, not
  distributed; 150 `ncbi_train_v3` genomes, the 16 tuning genomes excluded). The source values are float32; the fixed-point values
  are the definition now (max quantisation error 3e-8, see `verify_trees.json`).
- Table selection for a contig: `g* = argmin_g |grid[g] - gc|` in float64, FIRST minimum on ties, where
  `gc = (#G + #C) / max(1, n)` over the upper-cased contig (n counts every byte, N included).
- A mean LLR is `((double)S / (double)cnt) * 2^-24` with `S` = exact int64 sum of the `q` values and `cnt` the number
  of valid hexamers (0.0 if `cnt == 0`). Integer sums make the value independent of summation order (any GPU
  reduction is fine).

## `v3_bundle.json`

Plain JSON (no NaN/Infinity anywhere). Every float64 is serialised with Python's shortest round-trip repr, so
`strtod` / nlohmann::json recovers the exact double.

```
format              "dgf-v3-bundle"
version             1
base_model          "lean_cl1_edge"   (the ONLY network whose raw scores are valid inputs; lean_cl1_edge/v3_bundle.json)
checkpoint          the base model's checkpoint;  engine_sidecar: the deployed engine's sidecar (relative to repo root)
hexamer_table       "v3_hexamer.bin";  hexamer_table_sha256;  hexamer_scale_log2 = 24
params              { tp5, s5, dc, tp3, use_p3, s53, t53, lock_min_len }     (see V3_SPEC.md section 7)
length_edges        [0, 150, 240, 360, 600]       bin i = [edges[i], edges[i+1]), last bin open-ended; length = stop - start
length_thresholds   [0.7415, 0.6938, 0.6462, 0.5746, 0.4792]   == the sidecar's length_threshold_bins (cl1 score bins)
constants           MINLEN 90, MIN_INSIDE 90, OVL_COMP 60, WIS_BUDGET 60, NO_ROW_SCORE -0.1, NO_ROW_RELPOS -1.0,
                    N_START_MIN_DIST 90
codons              starts ["ATG","GTG","TTG"]; stops {"11": [TAA,TAG,TGA], "4": [TAA,TAG], "25": [TAA,TAG]}
features            {open5: [16 names], open3: [12 names], both_open: [8 names]}   -- column order of X
models              {open5, open3, both_open}: each
                      baseline    float64   (sklearn _baseline_prediction, log-odds)
                      n_features  int
                      link        "sigmoid"
                      trees       [ {feature[], threshold[], missing_left[], left[], right[], is_leaf[], value[]} ... ]
provenance          fit script, AUCs, tuning objective
```

Tree arrays are struct-of-arrays over the nodes of one tree; node 0 is the root.
`feature` int (column into the model's feature vector), `threshold` float64, `missing_left` 0/1, `left` / `right`
node indices, `is_leaf` 0/1, `value` float64 (leaf contribution; meaningless on internal nodes). Sizes: open5 172
trees / 10,492 nodes, open3 138 / 8,418, both_open 300 / 9,034; at most 61 nodes (31 leaves) per tree.

Inference for one feature row `x` (float64):

```
raw = baseline
for tree in trees (in file order):                 # sequential, double precision
    i = 0
    while not is_leaf[i]:
        v = x[feature[i]]
        go_left = isnan(v) ? missing_left[i] : (v <= threshold[i])
        i = go_left ? left[i] : right[i]
    raw += value[i]
p = 1.0 / (1.0 + exp(-raw))                       # libm exp, double
```

This is exactly sklearn 1.7.1 `HistGradientBoostingClassifier.predict_proba` (`verify_trees.json`: the numpy
re-implementation `v3ref.Forest` is bit-identical to sklearn -- raw and probability -- on all 593,484 rows of the
tuning, community, CAMI GSA and CAMI MEGAHIT feature sets). Rows are independent (parallelise over rows); keep the
per-row tree sum sequential in file order to stay bit-exact. Features are never NaN in v3; the NaN branch exists
only for completeness.

## Regenerating

The study's exporter and the bundle fit that preceded it are not distributed. The code repository's
`gene-finder tune-partial` fits partial-gene assets for a checkpoint and writes them in this format
(`gene_finder/inference/post_processing/partial_genes/assets.py`; `wiki/Partial-Genes.md` there).
