# Reproducing the paper

This repository holds **one paper** - `paper/DGF.tex` (main text, Methods and Extended Data),
`paper/DGF_Supplementary.tex` (Supplementary Information) and
`paper/DGF_DisplayItems.tex` (the display items on their own) - plus every script and result file
that produces a number, table or figure in it.

```
paper/      the three documents, their generated .tex inputs, references.bib, figures/, diagrams/,
            source_data_short/ (Source Data, one .xlsx per display item); the three PDFs are tracked
code/       every producer: the build stages, the measurement producers, and copies of the ablation and
            partial-gene code they need
data/       result JSONs and cached calls (tracked), plus the Zenodo data archive unpacked in place (DATA.md)
manifests/  genome accessions and panel definitions
```

## Setup

1. **Code repository.** Clone the public DeepGeneFinder repository (https://github.com/burstein-lab/DeepGeneFinder, release
   tag `v0.2.4`) and point `DGF_REPO` at it (default: `../DeepGeneFinder` next to this repository). The build
   imports its `gene_finder` package (fragment scorer, metrics, GFF reader); install it in an environment (CPU is
   enough) and set `DGF_VENV` to that interpreter:
   ```bash
   export DGF_REPO=/path/to/DeepGeneFinder
   python3.12 -m venv env && env/bin/pip install -e "$DGF_REPO[analysis]" -c constraints.txt \
       --extra-index-url https://download.pytorch.org/whl/cpu
   export DGF_VENV=$PWD/env/bin/python
   ```
   The `analysis` extra adds matplotlib (figures) and openpyxl (Source Data, Supplementary Data 1); NumPy, pandas
   and SciPy come with the package itself. `constraints.txt` pins the versions the committed outputs were built with
   (Python 3.12), so that the figure PNGs verify byte for byte. Its NumPy and SciPy versions have no wheels for
   Python 3.13 or newer, hence `python3.12`. `pip install` needs `git` and a C/C++ compiler (for example
   `sudo apt install git build-essential`): the code repository's `bioenc` dependency is installed from a pinned git
   commit and builds a C++ extension. Re-running measurements needs more (below).
2. **Data archive.** Download `paper_data.zip` from the Zenodo record (https://doi.org/10.5281/zenodo.25100477) and
   unzip it at the root of this repository (`unzip paper_data.zip`). Its members are `data/...`, so the files land
   at the paths DATA.md lists. `models.zip` from the same record is needed only to re-run measurements and for one
   optional build step (below). Unzip it (members `models/genemodel/...`) in the code repository clone with
   `unzip -n` (the clone already holds the released model), or elsewhere and point `DGF_MODELS` at the unzipped
   `models/genemodel/`.
3. **Tools.** The build always runs `pdflatex` and `bibtex` (TeX Live) and `pdfinfo` (poppler; it reports the page
   counts). `rsvg-convert` (or Inkscape) is needed only when the Fig. 1 SVG changes or its PDF/PNG renders are
   missing (`code/diagrams/make_fig1_v7.py`).

Locations shared by several producers are environment variables with neutral defaults in `code/paths.py`
(`python code/paths.py` prints them). Only `DGF_VENV` and `DGF_REPO` matter for the build; the others
(`DGF_MODELS`, `DGF_DATA_SPECIES`, `DGF_DATA_G100`, `DGF_EXTERNAL`, `DGF_CONDA`, `DGF_WORK`,
`DGF_RIBORET_DIR`, `DGF_TUNE_DIR`, `DGF_EVAL_V3`, `DGF_LD_LIBRARY_PATH`) are needed only to re-run
measurements. Variables used by a single producer are documented where that producer is described below or in its
docstring. `DGF_OUTDIR` always means the output directory of the one producer being run. `ncbi_train_v3` and
`ncbi_eval_v3` (here `DGF_TUNE_DIR` and `DGF_EVAL_V3`; `DGF_TUNE_DIR` and `DGF_EVAL_DIR` in the code repository)
are the code repository's directory names for the 684 training and 98 development genomes; their accession lists
are in the code repository's `scripts/data/genome_sets/` (`train_684.tsv`, `eval_98.tsv`), and the genomes as used
are in `genomes_dgf.zip` of the Zenodo record (DATA.md). Here `DGF_EVAL_DIR` is not one fixed
location: each producer that reads it documents which genomes it expects.

## Build

```bash
export DGF_REPO=/path/to/DeepGeneFinder DGF_VENV=/path/to/python
bash build.sh            # every generated input, figure, Source Data and the three PDFs (CPU, ~30 min)
bash build.sh --fast     # reuses the committed CAMI II score JSONs instead of re-scoring (~20 min less)
bash verify_build.sh [--fast]  # rebuild, then check the listed generated files are REGENERATED and byte-identical to .verify_baseline/
bash verify_build.sh --pdf     # no rebuild: were the tracked PDFs built from the current inputs?
```

No GPU and no network: the build reads committed result JSONs and cached caller predictions; the build fails on
any LaTeX error or undefined citation / reference.

**What `verify_build.sh` checks.** It rebuilds and compares the files in its `FILES` list: the generated `\input`
files of the three documents (`paper/numbers*.tex` except the hand-maintained `numbers_article.tex`, the `tab_*.tex` tables, `data/cami/tab_cami_*.tex`), the staged stage-1/2 outputs that the tables and figures are drawn from
(`data/cami/cami_p012.json`, `runtime.json`,
`results/{gsa,megahit}_novel_genus.json`, `data/species_out/runtime_profile.json`), the Supplementary Data 1 CSV,
the Fig. 1 SVG, the PNG of each of the nine other `\includegraphics`'d figures, and the drawn-value JSON of the four
of them that write one (`ablation_ed`, `cami_length_ed`, `megahit_p2_short`, `runtime_ed_mh`).
Each must be REGENERATED by this run (a failed stage leaves a stale file that a content-only diff calls
"identical") and byte-identical to `.verify_baseline/`. `--fast` leaves out the two scorer outputs that only the
skipped re-score writes (`results/{gsa,megahit}_novel_genus.json`). The figure PDFs are
checked for freshness only (Matplotlib stamps PDF/SVG figures with the render time), and the three paper PDFs only
against the sha256 record that the build writes right after compiling them (`paper/.pdf_inputs.sha256`: every input
and the PDFs; `verify_build.sh --pdf`), not by content. Not compared: the Source Data workbooks
(`paper/source_data_short/`), `data/supp/` other than the CSV, most of the JSONs the
build rewrites under `data/heldout_g100/out/`, the test-panel manifests, and the content of figure PDFs. The GPU producers and
every timing are outside `build.sh` ("Re-running the measurements"). The baseline was recorded with Python 3.12.3
and the versions in `constraints.txt`, with Liberation Sans standing in for Arial (not installed). The PNG bytes
depend on these versions and on the installed fonts: an environment without the constraints (or with Arial) can
give DIFFERS for figure PNGs whose drawn values (their JSON) are identical; the numbers, tables and PDF text do not
depend on them.

One step runs only when its inputs are present and otherwise keeps its committed output:
`code/producers/count_variant_params.py` (stage 1; parameter counts, `data/species_out/variant_params.json`) needs the six speed-preset
checkpoints (models archive, DATA.md; `DGF_MODELS`), the GeneLM environment and Balrog's torch-hub models in
`data/cami/work/balrog_tmp` (not distributed). A CAMI II Balrog run (`code/cami/run_callers.py <set> --tools
Balrog`) leaves them there; without one, download them into that directory in the balrog2 environment:
`$DGF_CONDA/envs/balrog2/bin/python -c "import torch; torch.hub.set_dir('data/cami/work/balrog_tmp');
[torch.hub.load('Markusjsommer/balrog_models:main', m, trust_repo=True) for m in ('geneTCN', 'tisTCN')]"` (network).

## What the paper is built from

Every measured value in the text is a macro from a generated `numbers*.tex`; `numbers_article.tex` keeps the few
documentation-sourced constants, each with its source. Stage = `build.sh`'s.

| item (`\input` / `\includegraphics`) | producer | reads | stage |
|---|---|---|---|
| `numbers.tex`, `numbers_article_gen.tex` | `code/make_numbers.py` (runs `make_numbers_article.py`) | `data/species_out/*.json`, `data/heldout_g100/out/*.json`, `data/cami/*.json`, `data/aux/data_versions.json` | 4 |
| `numbers_genus.tex`, `tab_verified_starts_short.tex` (Table 1), `tab_ecocyc_short.tex` (Table 2), `tab_pe1_starts.tex` (Extended Data Table 1), `tab_gene_sets.tex` (Extended Data Table 2) | `code/heldout_g100/make_paper_genus.py` (in `reproduce_paper_g100.sh`) | `data/heldout_g100/out/` (from `preds_cache/`, `sp_gff/`, the genome GFFs), `data/species_out/ecocyc.json`, `data/ribo_ret/tis_ribo_ret.json` | 3 |
| `figures/pr_supp_genus` (Extended Data Fig. 2) | `code/heldout_g100/render_genus_figs.py` (`code/figures/fig_pr_supp.py`) | `data/heldout_g100/out/roc.json`, `bench100.json` | 3 |
| `../data/cami/tab_cami_main_tp.tex` (Table 3), `tab_cami_resources.tex` (Extended Data Table 3), `tab_cami_cut.tex` (Supplementary Table 1) | `code/cami/build_tables.py` | `data/cami/results/*.json` (`code/cami/score_cami.py`), `runtime*.json`, `data/cami/variants/results/` | 1 |
| `numbers_windowgrid.tex` | `code/make_window_grid.py` | `data/species_out/window_grid.json` | 4 |
| `numbers_gpuproj.tex` | `code/make_gpu_projection.py` (a projection from specifications) | `data/cami/runtime_short.json`, `data/cami/maxthreads/`, `data/species_out/runtime_profile_variants.json` | 4 |
| `numbers_archaea_f1.tex`, `tab_aoa_ed_short.tex` (Extended Data Table 4) | `code/archaea/make_archaea_f1.py`, `make_ed_table.py` | `data/archaea/f1_archaea175.json`, `manifests/archaea_one_per_genus_175.csv` | 4 |
| `diagrams/fig1_method_v7` (Fig. 1) | `code/diagrams/make_fig1_v7.py` | `paper/numbers.tex` | 5 |
| `figures/mechanism_short` (Fig. 3), `mechanism_ed` (Extended Data Fig. 6) | `code/figures/fig_mechanism.py [--short]` | `data/species_out/interp_controls.json`, `interp_mechanisms.json` | 5 |
| `figures/megahit_p2_short` (Fig. 2) | `code/figures/fig_megahit.py --short` | `data/cami/cami_p012.json`, `runtime_short.json`, `variants/results/` | 5 |
| `figures/ablation_ed_ab`, `ablation_ed` (Extended Data Fig. 1a, b) | `code/figures/fig_ablation_ab.py`, `fig_ablation_ed.py` | `data/species_out/window_grid.json`, `data/heldout_g100/out/reranker_all_g100.json` | 5 |
| `figures/runtime_ed_mh` (Extended Data Fig. 4) | `code/figures/fig_runtime_ed.py --megahit-only` | `data/species_out/runtime_profile.json` (stage 2: `code/producers/run_runtime_profile.py`), `scoring_split.json` (`code/producers/run_scoring_split.py`) | 5 |
| `figures/pr_ed` (Extended Data Fig. 5) | `code/figures/fig_pr_ed.py` | `data/pr_ed/pr_ed.json` | 5 |
| `figures/cami_length_ed` (Extended Data Fig. 3) | `code/figures/fig_cami_length_ed.py` | `data/cami/cami_p012.json` | 5 |
| Supplementary Table 2 (translation-table selection) | written by hand in `DGF_Supplementary.tex` | the classifier of the code repository (`gene_finder/codon_table/`, `wiki/Genetic-Code-Detection.md`) | -- |
| Supplementary Table 3 (software and data versions) | written by hand in `DGF_Supplementary.tex`; its release dates and revisions are `\dv*` macros of `numbers_article_gen.tex` | `data/aux/data_versions.json` | 4 |
| Source Data (`paper/source_data_short/`) | `code/make_source_data_short.py` (its builders are in `make_source_data.py`) | the same JSONs + the figures' drawn-value JSONs | 6 |
| Supplementary Data 1 (`data/supp/`) | `code/make_genome_sets.py` | `$DGF_REPO/scripts/data/genome_sets/{train_684,eval_98}.tsv`, `manifests/*.csv` | 6 |

Every result JSON names its producer in its own provenance fields or in the docstring of the script that writes it
(`grep -rl <file name> code/`).

## Re-running the measurements

The JSONs above are the recorded outputs of the measurements below. Re-running them needs a GPU, the third-party
callers or data that the build does not need; none of them is part of `build.sh`. The command lines recorded in the
result files (`cmd` fields under `data/`) are those of the runs: they use the pre-release `dgf_infer` flag `--meta`
(re-ranker off), which the released code calls `--no-gbm`, and placeholder paths (`$PAPER_REPO`, `$DGF_VENV_DIR`, ...)
for the machine's directories. The two scripts that replay recorded commands (`measure_gpu_memory.py`,
`run_runtime_profile_variants.py`) map them to the local machine first (`code/producers/dgf_engines.py`, `local_cmd`:
repository paths, this GPU's engines, `--meta` -> `--no-gbm`).

**C++ engine.** The DGF measurements score through the C++/TensorRT engine. Install it from pip with the code
repository in a GPU environment of its own (the build's `constraints.txt` pins a CPU PyTorch):
`pip install -e "$DGF_REPO[cuda13]"` (NVIDIA driver 580 or newer; `[cuda12]` for driver 525 or newer, as the code
repository's `wiki/Installation.md` describes), then point the producers at its binary, with `DGF_LD_LIBRARY_PATH`
left unset (the package brings TensorRT):
```bash
export DGF_INFER=$(python -c "from gene_finder.utils.default_paths import default_dgf_infer; print(default_dgf_infer())")
```
Or build `gene_finder_cpp` from source as the code repository's `wiki/Cpp-Engine.md` describes (CUDA, TensorRT); that
`dgf_infer` also needs `$DGF_LD_LIBRARY_PATH` (TensorRT libraries). Either way, deploy each model for the local GPU
with `python -m gene_finder deploy --ckpt <stem>.pt` (from `$DGF_REPO`; one engine per model under
`outputs/rt_engines/<gpu>/<stem>/`).

**DGF model set and backend.** Every DGF producer takes its models from `code/dgf_models.py`: role `cl1` is the
released model `lean_cl1_edge`, `c048` .. `c004w16` the six speed presets `lean_cl1_edge_fast_*` (the paper shows
c048, c016w24 and c004w16), read from `DGF_MODELS`. `DGF_BACKEND=cpp` (default) scores through the deployed
C++/TensorRT engines (`$DGF_REPO/outputs/rt_engines/<gpu>/<stem>/<stem>.singlepass.json`, built with
`python -m gene_finder deploy --ckpt <stem>.pt`) with `code/dgf_cpp.py`, which runs the `benchmark-genome
--cpp-sidecar` protocol (fp16, sidecar thresholds, re-ranker on contigs >= 100 kb, every record scored).
`python code/dgf_models.py` lists the assets and fails if one is missing.

```bash
# paired base-vs-re-ranker scoring on the genus panel, all 7 variants -> data/heldout_g100/out/reranker_all_g100.json
python code/heldout_g100/measure_reranker_all.py
#   then promote the released model's re-ranked calls into the slot stage 3 reads:
P=data/heldout_g100/out/preds_cache; rm -rf $P/DGF_cl1 && cp -r $P/DGF_cl1_edge_gbm $P/DGF_cl1
python code/rerun_gbm_producers.py --stage ecocyc     # data/species_out/ecocyc.json (E. coli K-12 / EcoCyc);
#   without the speed presets it scores the default model only and keeps the presets' committed rows
python code/rerun_gbm_producers.py --stage roc        # data/heldout_g100/out/roc.json RefSeq block (the DGF curve
#   of pr_supp_genus)
PE_EXTRA_TOOLS="$(python code/dgf_models.py --pe-extra)" PE_OUTNAME=pe_stratification_g100_allvariants.json \
  DGF_OUTDIR=data/heldout_g100/out DGF_SPGFF=data/heldout_g100/sp_gff python code/heldout_g100/pe_stratify_g100.py
python code/producers/pr_ed.py dgf                    # DGF's pre-threshold scores, panel + Ribo-RET genome (GPU)
python code/producers/pr_ed.py riboret                # Ribo-RET baselines re-run with their scores (CPU)
python code/producers/pr_ed.py riboret GeneLM         #   and GeneLM (GPU)
python code/producers/pr_ed.py curves                 # data/pr_ed/pr_ed.json (CPU; prerequisites below)
python code/producers/run_decoder_ablation.py         # decoder_ablation_dev.json (GPU)
python code/producers/interp_controls.py              # interp_controls.json (CPU)
python code/producers/interp_mechanisms.py            # interp_mechanisms.json (CPU, ~1 h)
```
`pr_ed.py curves` checks that each curve ends at its table's value and needs, besides the two stages above (whose
outputs are not distributed, except `dgf_candidates_riboret.npz`), two CAMI II inputs per assembly that are not
distributed either: DGF's raw scores `data/cami/calls/<set>/raw_dgf_lean_cl1_edge.npz`, written by the Python-path
run of DGF's Table 3 rows with `--save-raw` (`code/dgf_partial/run_dgf.py --dataset cami_<set> --ckpt
<lean_cl1_edge.pt> --bundle data/dgf_partial/lean_cl1_edge --save-raw`, GPU), and the baselines' own GFF output under
`data/cami/work/runs/<set>/`, kept by `code/cami/run_callers.py <set>` (CAMI II paragraph below). The `riboret` stage
reads `$DGF_RIBORET_DIR` and requires each re-run call set to equal the stored calls in `data/ribo_ret/calls/`, which
`code/ribo_ret/run_callers.py` writes (Ribo-RET paragraph below; not distributed).
`run_decoder_ablation.py`, `interp_controls.py` and `interp_mechanisms.py` read the released checkpoint (`code/dgf_models.py`, role `cl1`) and the genomes through the code
repository's own path variables (`gene_finder/utils/default_paths.py`), not `DGF_EVAL_V3`: `DGF_EVAL_DIR` = the 98
development genomes (default `$DGF_WORK_DIR/ncbi_eval_v3`; the first 98 sorted FASTAs are used) and, for
`run_decoder_ablation.py`, `DGF_TUNE_DIR` = the training directory whose last 32 genomes tune the thresholds (default
`$DGF_WORK_DIR/ncbi_train_v3`). `DGF_WORK_DIR` is the code repository's name for this repository's `DGF_WORK`.
`interp_controls.py` also reads the training-window cache `cache/sp_up90st60_det.npz` in the code repository (the
windows of the first 668 training genomes), which that repository's `gene-finder build-halo-cache` writes with its
defaults (`wiki/Training.md`, the table-11 base); the development-genome windows it builds itself.
`interp_mechanisms.py` takes each genome's phylum from the committed `data/species_out/taxonomy_cache.json` (NCBI
Taxonomy, August 2026), which `code/producers/lookup_taxonomy.py` writes (network; it adds only the genera the file
lacks, and `--out <new file>` rebuilds it from scratch).

**Genus-disjoint panel and its callers** (stage 0): `code/REPRODUCE_G100.md` builds the 100-genome panel, the
Swiss-Prot verified-start GFFs and every caller's prediction cache (`data/heldout_g100/out/preds_cache/`, in the
data archive).
Third-party callers: `code/producers/install_baselines.sh` (Glimmer3, FragGeneScan; conda env `dgfbase`),
`install_balrog2.sh` (Balrog), `install_genelm.sh` (GeneLM: clone https://github.com/Bioinformatics-UM6P/GeneLM at
commit `f05cabf` into `$DGF_EXTERNAL/GeneLM` first, Supplementary Table 3); Prodigal is `pyrodigal`;
GeneMarkS-2 and MetaGeneMark-2 are licensed downloads unpacked under `$DGF_EXTERNAL` (or `DGF_GMS2` / `DGF_MGM2`).

**CAMI II marine** (Table 3, Fig. 2, Extended Data Figs. 3 and 5e,f, Extended Data Table 3, Supplementary
Table 2). `code/cami/fetch_cami.sh` downloads the raw data (md5-checked; 1.8 GB),
`code/cami/make_contigs.py` rebuilds both contig FASTAs, and the ground truth (cached in `data/cami/<set>/frags.npz`
+ `data/cami/annotation/`) is derived in order by `code/cami/gt_01_annotation.py` (NCBI annotation of the source
sequences), `gt_01b_training_overlap.py` (overlap with DGF's training genomes), `gt_02_megahit_subsample.py`
(subsample of the MEGAHIT assembly), `gt_03b_megahit_align.py` (contig placement) and `gt_03_build_gt.py` (scored
contigs and contig-local ground truth). Rebuilding the ground truth needs the 977 source genomes: run
`fetch_cami.sh --genomes` to unpack them as well (3.6 GB). Callers: `code/cami/run_callers.py <set> --tools ...`
(timed; DGF through `dgf_infer`), `code/cami/run_maxthreads.py run` (the max-thread timing of Table 3),
`code/cami/run_variants.py run|score` (the speed presets). Scoring and tables are build stage 1
(`score_cami.py`, `build_tables.py`). DGF's table rows are the Python-path calls of
`code/dgf_partial/run_dgf.py --dataset cami_gsa|cami_megahit --ckpt <lean_cl1_edge.pt> --bundle
data/dgf_partial/lean_cl1_edge` (file names and JSON keys label partial-gene calling on as `v3` and off as
`v0`); `code/dgf_partial/compare_backends.py` gives the
Python-vs-C++ agreement (`data/dgf_partial/backend_check/`). Balrog and GeneLM were run on both assemblies once
(each run takes a day or more); `run_maxthreads.py` does not re-time them, so their Table 3 times are those runs'
(`timing_source` in `data/cami/runtime_short.json`).

**Run time.** All timings are on one laptop (Intel Core i9-14900HX, 32 GB RAM, NVIDIA GeForce RTX 4080 Laptop GPU).
The GPU power limit was not the same for every run. In Table 3 (`machine.gpu_power_limit` of each run in
`data/cami/runtime_short.json`), DGF ran at 150 W on the gold-standard assembly and at 175 W on MEGAHIT; Balrog and
GeneLM ran under a low-power profile at 80 W (gold standard) and 55 W (MEGAHIT). Stage profile (`runtime_ed_mh`):
`python code/producers/run_runtime_profile.py --measure` (idle GPU, engines, nsys) writes
`data/species_out/runtime_profile_raw.json`; build stage 2 reduces it. The speed presets' profiles:
`code/producers/run_runtime_profile_variants.py`; GPU memory: `code/producers/measure_gpu_memory.py`.

**Archaea** (Extended Data Table 4; Results, "Generalization to archaea"). `code/archaea/make_archaea_f1.py` and
`make_ed_table.py` (build stage 4) read the committed per-genome results `data/archaea/f1_archaea175.json` and the
panel taxonomy `manifests/archaea_one_per_genus_175.csv`, and write `numbers_archaea_f1.tex`,
`tab_aoa_ed_short.tex` and the Source Data inputs `data/archaea/ed_table4/`. The JSON comes from
`code/archaea/run_f1.py` (GPU), which scores the deployed `lean_cl1_edge` engine with the `benchmark-genome
--cpp-sidecar --rerank` protocol against the NCBI (PGAP) annotations: `run_f1.py archaea175` (175 complete RefSeq
archaeal genomes, one per genus, NCBI Datasets, 28 October 2026, as `<name>.fasta` / `.gff` in
`$DGF_ARCHAEA_GENOMES`, default `data/archaea/genomes`). It needs `dgf_infer` (`$DGF_INFER`) and a deployed
engine (C++ engine paragraph above); after such a run, `--rescore` re-scores its saved predictions on the CPU. The
genomes as used are in the data archive (`data/archaea/genomes/`, DATA.md); they were downloaded with the NCBI
`datasets` command-line tool from the accessions in the manifest.

**Window grid** (Extended Data Fig. 1a). `code/ablation_studies/` holds the equal-budget screen of all 15 encoder-window
combinations (`window_grid/run_grid.py`, cache from `window_grid/cache.py`); `code/ablation_studies/README.md` maps it
to its paper values. It trains small per-ORF screening models (`screen_models.py`, with the encoder blocks vendored in
`screen_blocks.py`, so they do not depend on the code repository's model classes) and needs the DeepGeneFinder
package (ORF finder, encoder, WIS, GFF reader), `$DGF_TUNE_DIR` / `$DGF_EVAL_V3`, a CUDA GPU and a candidate cache in
`$DGF_ABLATION_CACHE` (default `$DGF_WORK/ablation_cache`; 2.2 GB, not distributed, rebuilt by the cache script). Runs
are unseeded and reproduce to run noise (replicate difference 0.0012). The records of the published runs are in
`data/ablation_studies/`; `python code/ablation_studies/check_results.py [--params]` (CPU, seconds; run by the build)
checks that `data/species_out/window_grid.json` equals those records. Not regenerated from here: the logs of the first
window-grid run were not kept (its values are in the write-up in `data/ablation_studies/window_grid/`).

**Ribo-RET** (Table 2): `code/ribo_ret/record_processing.py`, `riboret_process.py` (read processing, cutadapt),
`build_truth.py`, `run_callers.py`, `score_tis.py` -> `data/ribo_ret/`. Their inputs are in `$DGF_RIBORET_DIR`
(default `data/ribo_ret/source`, git-ignored): `ref/genomic.fna` / `.gff` (E. coli BW25113, GCF_000750555.1) and the
P-site arrays `ribo/ret/` that `riboret_process.py --out` writes from the public reads (SRR8156056, PRJNA503765).

Re-scoring a panel with a later code state need not reproduce a committed number to the last digit.
`code/rerun_gbm_producers.py` writes, next to each result, a `*_botharms.json` with two arms of one run, scored with
the same models and code: without the re-ranker (`no`) and with it (`gb`). Read a re-ranker effect as the difference between these two arms, never
by differencing against a committed value from a different code state.
