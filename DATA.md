# Data

The paper's materials are in three places: this repository, the DeepGeneFinder code repository and two Zenodo
records.

| where | holds |
|---|---|
| this repository (https://github.com/burstein-lab/DeepGeneFinder_Paper) | the manuscript, every producer, the tracked result JSONs and cached calls, the manifests |
| DeepGeneFinder code repository (https://github.com/burstein-lab/DeepGeneFinder, release tag **v0.2.4**; `DGF_REPO`) | the `gene_finder` package, the C++ engine, the released model `lean_cl1_edge` |
| Zenodo record (https://doi.org/10.5281/zenodo.25100477) | `paper_data.zip`: genomes, reference annotations and caller predictions that the build reads, and the archaeal genomes (below); `genomes_dgf.zip`: the code repository's training, development and table-4/25 training genomes (below) |
| the same Zenodo record (`DGF_MODELS`) | `models.zip`: the released model and its six speed presets (below) |

## In this repository

`paper/`, `code/`, `data/` (tracked files), `manifests/`, `build.sh`, `verify_build.sh`, `REPRODUCE.md`: the three
documents with their built PDFs, every script that produces a number in them, the result JSONs and cached calls,
and the genome accessions. The `.gitignore` keeps genomes, caches and raw downloads out. With the data archive and
the code repository, `build.sh` regenerates every table, figure, Source Data file and PDF with no GPU, no network
and no third-party caller (REPRODUCE.md, "Build").

## Data archive (Zenodo)

`paper_data.zip` in the Zenodo record: 584 MB, about 2.3 GB unpacked. Unzip it at the root of this repository
(`unzip paper_data.zip`); its members are `data/...`, so every path below lands under `data/`. It also holds
`SHA256SUMS` (unzipped next to `data/`), the sha256 of each of its 3,335 data files: check them with
`sha256sum -c SHA256SUMS`. Its files all carry the date 2026-12-01, not their download dates (those are recorded in
`data/aux/data_versions.json`). The build (REPRODUCE.md, "Setup" step 2) needs it; rows marked "re-running only" are
read only when a measurement is re-run (REPRODUCE.md, "Re-running the measurements").

| path | size | contents | needed by |
|---|---|---|---|
| `data/heldout_g100/out/preds_cache/` | 163 MB | every caller's predictions on the genus-disjoint panel; keep its directories exactly as distributed: `code/producers/build_figure_data.py` reads every one of them | build stage 3 |
| `data/heldout_g100/out/genelm_cache/` | 11 MB | GeneLM predictions on the same panel | build stage 3 |
| `data/heldout_g100/genomes/` | 1.0 GB | RefSeq FASTA + GFF of the 173 downloaded candidate genomes, including the 100 panel genomes, as used | build stages 3-4 |
| `data/heldout_g100/panel100/` | 217 MB | the GFFs of the 100 panel genomes as the baseline scorer reads them (byte-identical to those in `genomes/`, which holds their FASTAs) | build stage 3 |
| `data/heldout_g100/sp_gff/` | 3 MB | verified-start GFFs from curated Swiss-Prot proteins | build stages 3-4 |
| `data/heldout_g100/sp_cache/{sp_faa,sp_tblastn}/`, `sp_cache_new/{sp_faa,sp_tblastn}/` | 117 MB | the Swiss-Prot proteins and their tblastn mapping (protein-evidence tiers) | build stage 3 |
| `data/external/eval_swissprot/` | 7 MB | E. coli K-12 MG1655 only (RefSeq GCF_000005845.2), with its EcoCyc-referenced annotation | build stage 4 |
| `data/external/runtime_rep/` | 5 MB | the representative genome of the run-time measurements | re-running only |
| `data/archaea/genomes/` | 829 MB | RefSeq FASTA + GFF (`<name>.fasta` / `.gff`) of the 175 archaeal genomes of Extended Data Table 4, as used (downloaded 28 October 2026; accessions in `manifests/archaea_one_per_genus_175.csv`) | re-running only (`code/archaea/run_f1.py`) |

The genomes ship as used because RefSeq annotations and Swiss-Prot releases change over time: an accession pins
the sequence, not its annotation (8 of the 100 panel accessions are already at version `.2`), so a later download
can give different CDS calls and a different F1.

## Genomes archive (Zenodo)

`genomes_dgf.zip` in the Zenodo record: 1.3 GB, about 5.6 GB unpacked. It holds the genomes the code
repository's models were trained, tuned and developed on, as used, in the layout its tools read. Unzip it at the root
of a code repository clone (`unzip -n genomes_dgf.zip`) and check it there with
`sha256sum -c work/genomes_dgf.SHA256SUMS`:

| path | contents |
|---|---|
| `work/ncbi_eval_v3/` | the 98 table-11 development genomes (`<name>.fasta` / `.gff`; the code repository's `DGF_EVAL_DIR` default, this repository's `DGF_EVAL_V3`) |
| `work/ncbi_train_v3/` | the 684 table-11 training and tuning genomes (`DGF_TUNE_DIR`) |
| `data/full_table/train/t4/`, `t25/` | the 105 table-4 and 27 table-25 genomes of the training slice (`<accession>.fna` / `.gff`; `manifests/training_slice_t4t25.csv`) |

Every file matches the md5 recorded in the code repository's `scripts/data/genome_sets/{eval_98,train_684}.tsv` and
`scripts/data/full_table/full_table_genomes.tsv`. Its download commands fetch the same genomes from NCBI, but
re-annotated GFFs can differ from these.

## Models archive (Zenodo)

Two files in the Zenodo record (https://doi.org/10.5281/zenodo.25100477):

| path | contents | needed by |
|---|---|---|
| `models/genemodel/` (`models.zip`, 14 MB) | the released model `lean_cl1_edge` and the six speed presets `lean_cl1_edge_fast_{c048,c032,c016w24,c008w24,c008w12,c004w16}`: checkpoints, thresholds, re-ranker and partial-gene assets (the paper shows c048, c016w24 and c004w16); checksums in `models/MANIFEST.sha256` | re-running the DGF measurements; the optional parameter-count step of the build |

`models.zip` holds `models/genemodel/...`, `models/MANIFEST.sha256` and the weights license `models/LICENSE.md`.
Unzip it at the root of the code repository clone with `unzip -n models.zip` (`-n` keeps the files the clone
already holds: the released model, the manifest and the license), then check it with
`(cd models && sha256sum -c MANIFEST.sha256)`. Or unzip it elsewhere and point `DGF_MODELS` at the unzipped
`models/genemodel/`.

## Not distributed

These are rebuilt or downloaded from stable public sources when a measurement is re-run.

| path | how to obtain it |
|---|---|
| `data/cami/raw/`, `data/cami/contigs/`, `data/cami/work/` | the public CAMI II marine data: `code/cami/fetch_cami.sh` (md5-checked) and `code/cami/make_contigs.py`; `data/cami/work/runs/` holds the callers' own output, kept by `code/cami/run_callers.py` |
| `data/**/raw_*.npz` | raw DGF scores (`code/dgf_partial/run_dgf.py --save-raw`); the calls they produced are tracked. Needed only by the CAMI II precision-recall curves (`code/producers/pr_ed.py curves`, REPRODUCE.md) |
| `data/heldout_g100/sp_cache*/sp_db/`, `sp_cache*/sp_summary.json` | BLAST nucleotide databases of the panel genomes (`makeblastdb`) and the per-genome build summaries, rebuilt from the genomes by `code/heldout_g100/build_sp_heldout.py` |
| `data/ribo_ret/source/` | the E. coli BW25113 reference (GCF_000750555.1) and the P-site arrays that `code/ribo_ret/riboret_process.py` rebuilds from the public reads (SRR8156056) |
| `data/ribo_ret/calls/*.tsv.gz`, `data/ribo_ret/truth_candidates.tsv.gz` | the callers' starts on BW25113 and the candidate truth table, rewritten by `code/ribo_ret/run_callers.py` and `build_truth.py`; their scores are in the tracked `tis_ribo_ret.json` / `tis_sites.tsv` |
| `data/pr_ed/dgf_candidates_panel100.npz`, `data/pr_ed/riboret/` | score caches and per-caller Ribo-RET tables rebuilt by `code/producers/pr_ed.py` (GPU) |

## Manifests

`manifests/test_genus_disjoint_100.csv`, `training_genomes.csv`, `training_slice_t4t25.csv` and
`archaea_one_per_genus_175.csv` give the assembly accession of every genome, and Supplementary Data 1 (`data/supp/`)
lists every genome the paper uses with its role. `training_genomes.csv` is not the paper's training set. Its 1,204
rows are the union of all genome sets of the project (training, development and evaluation catalogs; column
`source_dirs` names the sets of each genome), and the genus panel shares no genus with them. The paper's 684
table-11 genomes are those marked `ncbi_train_v3` (668 for training, 16 for checkpoint selection and threshold
tuning), its 132 table-4/25 training genomes are listed in `training_slice_t4t25.csv`, and the 98 development genomes
are those marked `ncbi_eval_v3`. The genus panel's accessions come from the selection TSVs in
`code/heldout_g100/` (`genomes_g100.tsv`, `new_candidates.tsv`); the accessions of `training_genomes.csv` are read by
`gff_meta()` in `code/heldout_g100/gen_manifests.py` from the pragmas NCBI writes into every RefSeq GFF
(`#!genome-build-accession`, `##species ...id=<taxid>`). The build never rewrites the two training files:
`gen_manifests.py` rebuilds them only with `--rebuild-training`, from a `$DGF_WORK` that holds all 1,204 genomes.
