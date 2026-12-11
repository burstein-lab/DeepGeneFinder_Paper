# CAMI II: every shipped DGF variant (the Table 3 / Fig. 2 speed-variant F1 come from these calls, scored with --subset novel_genus; the paper's timings come from run_maxthreads.py)

Producer: `code/cami/run_variants.py` (run_callers.py's DGF v0 / v3 tools and timing protocol, score_cami.py scoring). C++/TensorRT engine (`dgf_infer`, fp16), `--genetic-code 11 --no-gbm`; v3 adds `--partial-genes --partial-assets` (lean_cl1_edge: data/dgf_partial/lean_cl1_edge; presets: the engine's `.partial/`). F1 = exact-match F1 over all contig-length strata (`results/<set>.json`, stratum `all`). Wall = median process wall of 3 interleaved timed runs on the whole contig FASTA; Mbp/s = input bp / wall.

| variant | mode | set | P0 F1 | P1 F1 | P2 F1 | wall s | Mbp/s |
|---|---|---|---|---|---|---|---|
| lean_cl1_edge | v0 | gsa | 0.8708 | 0.8740 | 0.7277 | 4.93 | 51.6 |
| lean_cl1_edge | v0 | megahit | 0.8802 | 0.8812 | 0.8350 | 5.78 | 53.7 |
| lean_cl1_edge | v3 | gsa | 0.6969 | 0.8768 | 0.8891 | 5.16 | 49.3 |
| lean_cl1_edge | v3 | megahit | 0.8363 | 0.8827 | 0.8856 | 5.89 | 52.7 |
| lean_cl1_edge_fast_c048 | v0 | gsa | 0.8650 | 0.8696 | 0.7255 | 2.23 | 114.1 |
| lean_cl1_edge_fast_c048 | v0 | megahit | 0.8748 | 0.8762 | 0.8308 | 2.65 | 117.2 |
| lean_cl1_edge_fast_c048 | v3 | gsa | 0.6927 | 0.8726 | 0.8853 | 2.32 | 109.6 |
| lean_cl1_edge_fast_c048 | v3 | megahit | 0.8314 | 0.8781 | 0.8809 | 2.67 | 116.3 |
| lean_cl1_edge_fast_c032 | v0 | gsa | 0.8602 | 0.8656 | 0.7236 | 1.56 | 163.0 |
| lean_cl1_edge_fast_c032 | v0 | megahit | 0.8714 | 0.8731 | 0.8282 | 1.85 | 167.9 |
| lean_cl1_edge_fast_c032 | v3 | gsa | 0.6896 | 0.8697 | 0.8833 | 1.69 | 150.5 |
| lean_cl1_edge_fast_c032 | v3 | megahit | 0.8285 | 0.8753 | 0.8783 | 1.89 | 164.3 |
| lean_cl1_edge_fast_c016w24 | v0 | gsa | 0.8383 | 0.8510 | 0.7214 | 0.97 | 262.2 |
| lean_cl1_edge_fast_c016w24 | v0 | megahit | 0.8551 | 0.8590 | 0.8182 | 1.11 | 279.8 |
| lean_cl1_edge_fast_c016w24 | v3 | gsa | 0.6822 | 0.8573 | 0.8723 | 1.04 | 244.6 |
| lean_cl1_edge_fast_c016w24 | v3 | megahit | 0.8170 | 0.8624 | 0.8661 | 1.13 | 274.8 |
| lean_cl1_edge_fast_c008w24 | v0 | gsa | 0.8149 | 0.8359 | 0.7207 | 0.62 | 410.3 |
| lean_cl1_edge_fast_c008w24 | v0 | megahit | 0.8367 | 0.8432 | 0.8071 | 0.72 | 431.3 |
| lean_cl1_edge_fast_c008w24 | v3 | gsa | 0.6717 | 0.8439 | 0.8613 | 0.70 | 363.4 |
| lean_cl1_edge_fast_c008w24 | v3 | megahit | 0.8029 | 0.8474 | 0.8522 | 0.72 | 431.3 |
| lean_cl1_edge_fast_c008w12 | v0 | gsa | 0.8177 | 0.8377 | 0.7202 | 0.61 | 417.0 |
| lean_cl1_edge_fast_c008w12 | v0 | megahit | 0.8398 | 0.8460 | 0.8092 | 0.66 | 470.5 |
| lean_cl1_edge_fast_c008w12 | v3 | gsa | 0.6709 | 0.8452 | 0.8627 | 0.68 | 374.1 |
| lean_cl1_edge_fast_c008w12 | v3 | megahit | 0.8045 | 0.8498 | 0.8544 | 0.67 | 463.5 |
| lean_cl1_edge_fast_c004w16 | v0 | gsa | 0.8003 | 0.8254 | 0.7174 | 0.52 | 489.1 |
| lean_cl1_edge_fast_c004w16 | v0 | megahit | 0.8256 | 0.8334 | 0.7994 | 0.56 | 554.5 |
| lean_cl1_edge_fast_c004w16 | v3 | gsa | 0.6616 | 0.8332 | 0.8521 | 0.61 | 417.0 |
| lean_cl1_edge_fast_c004w16 | v3 | megahit | 0.7932 | 0.8375 | 0.8428 | 0.57 | 544.8 |

Timed GPU runs: 151 s of process wall in total (all reps); run date(s): 2026-10-27.

## Sanity check (lean_cl1_edge)

- gsa v0: calls vs data/cami/calls/gsa/dgf_cpp_lean_cl1_edge_v0.npz: identical (same calls, same order). F1 P0/P1/P2 0.8708/0.8740/0.7277; data/cami/results/gsa.json row (Python-path calls dgf_lean_cl1_edge_v0): 0.8708/0.8741/0.7278
- gsa v3: calls vs data/cami/calls/gsa/dgf_cpp_lean_cl1_edge_v3.npz: identical (same calls, same order). F1 P0/P1/P2 0.6969/0.8768/0.8891; data/cami/results/gsa.json row (Python-path calls dgf_lean_cl1_edge_v3): 0.6970/0.8768/0.8891
- megahit v0: calls vs data/cami/calls/megahit/dgf_cpp_lean_cl1_edge_v0.npz: identical (same calls, same order). F1 P0/P1/P2 0.8802/0.8812/0.8350; data/cami/results/megahit.json row (Python-path calls dgf_lean_cl1_edge_v0): 0.8802/0.8812/0.8350
- megahit v3: calls vs data/cami/calls/megahit/dgf_cpp_lean_cl1_edge_v3.npz: identical (same calls, same order). F1 P0/P1/P2 0.8363/0.8827/0.8856; data/cami/results/megahit.json row (Python-path calls dgf_lean_cl1_edge_v3): 0.8363/0.8827/0.8856
