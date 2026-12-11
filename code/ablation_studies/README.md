# Window grid (Extended Data Fig. 1a)

The equal-budget screen behind Extended Data Fig. 1a (all 15 encoder-window combinations), and the records of the
runs that produced the published values. The screen trains small **per-ORF** models (`screen_models.py`), not the
released single-pass model.

| Paper item | Paper input | Producer here | Run record (`data/ablation_studies/`) |
|---|---|---|---|
| ED Fig. 1a; `\gridBothLo/Hi`, `\gridUpOnlyHi`, `\gridStartOnlyHi` (Results) | `data/species_out/window_grid.json` | `window_grid/run_grid.py` (cache: `window_grid/cache.py`) | `window_grid/CONCLUSION.md` (13 combinations), `missing_results.json` + `missing_run.log` (2 combinations + up+start replicate) |

Files: `screen_lib.py` (candidates, features, evaluation recipe, focal loss), `screen_models.py` (GridModel),
`screen_blocks.py` (the encoder blocks, copied from the DeepGeneFinder package, whose released version has no per-ORF
model path), `check_results.py` (checks the paper inputs against the run records).

Requirements: the DeepGeneFinder package on `PYTHONPATH` (ORF finder, k=1 encoder, WIS, GFF reader), the genome
directories `$DGF_TUNE_DIR` (ncbi_train_v3) and `$DGF_EVAL_V3` (ncbi_eval_v3), and the candidate cache in
`$DGF_ABLATION_CACHE` (default `$DGF_WORK/ablation_cache`; 2.2 GB, not distributed; rebuilt by
`window_grid/cache.py`). Training needs a CUDA GPU. Runs are not seeded: a re-run reproduces values to run noise (0.0012
for the up+start replicate).

Not reproducible from here: the logs of the first grid run were not kept (its values are in `CONCLUSION.md`).

    python code/ablation_studies/check_results.py --params   # CPU: paper inputs == run records (20 checks)
