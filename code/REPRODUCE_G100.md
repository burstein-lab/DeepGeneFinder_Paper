# Reproduce: 100-genome genus-disjoint held-out benchmark (`heldout_g100/`)

The 100-genome genus-disjoint held-out panel: every genome was downloaded from RefSeq and checked to belong to a
genus **absent from all training and development data** (1,204 genomes, 841 genera).

- **Panel:** 100 table-11 genomes with >=20 Swiss-Prot-verified starts (50,183 verified starts).
  `manifests/test_genus_disjoint_100.csv` - no genus in training; 7 table-4 Mollicutes are
  excluded (`test_genus_disjoint_table4_excluded.csv`).
- **Callers (9):** DeepGeneFinder (`lean_cl1_edge`), GeneMarkS-2, Prodigal single, Prodigal meta, MetaGeneMark-2,
  GeneLM, FragGeneScan, Glimmer3, Balrog.
- **Two references:** RefSeq all-CDS exact match, and Swiss-Prot-verified N-termini.

All scripts are in `code/heldout_g100/`, all data in `data/heldout_g100/` (`genomes/`, `sp_gff/`, `out/`). Everything
reads from and writes to this repository; the only outside dependencies are the `gene_finder` package of the code
repository (`DGF_REPO`, default `../DeepGeneFinder` next to this repository) and its Python (`DGF_VENV`); see
`code/paths.py`. Genus-disjointness reads the committed `manifests/training_genera.csv`; the training corpus
(`DGF_WORK`) is needed only for `gen_manifests.py --rebuild-training` (see Manifests below).

### One-command regeneration (from the cached predictions; no GPU, no network)
```bash
bash code/heldout_g100/reproduce_paper_g100.sh       # build.sh runs it as stage 3
```
Regenerates every genus-panel artifact from `data/heldout_g100/out/preds_cache` + `genelm_cache`: the result JSONs
(start F1, RefSeq F1, bootstrap, PE tiers), `paper/numbers_genus.tex`, `tab_gene_sets.tex`,
`tab_verified_starts_short.tex`, `tab_ecocyc_short.tex`, `tab_pe1_starts.tex`, the figure `pr_supp_genus` and the
CSV manifests. It is deterministic and does **not** download genomes or run callers. The raw pipeline that produced
the caches (download -> verified-start build -> scoring of the 9 callers) is documented below.

Shared environment for the steps below:
```bash
PAPER=$PWD                           # this repository (run from its root)
HG=$PAPER/code/heldout_g100          # scripts
DATA=$PAPER/data/heldout_g100        # genomes, sp_gff, out
VENV=${DGF_VENV:-python3}
export DGF_EVAL_DIR=$DATA/genomes    # RefSeq FASTA+GFF
export DGF_SPGFF=$DATA/sp_gff        # verified-start GFFs
export DGF_OUTDIR=$DATA/out          # result JSONs + preds_cache/ + genelm_cache/
export DGF_PRODUCERS=$PAPER/code/producers  # run_genelm.py etc.
export DGF_TUNE_DIR=${DGF_TUNE_DIR:-${DGF_WORK:-$DGF_REPO/work}/ncbi_train_v3}  # DGF length-threshold tuning
```

## 1. Candidate selection (genus-disjoint from training)
```bash
# baseline pool, Swiss-Prot proxy >= 20, several genomes per genus allowed (116 genomes):
$VENV $HG/select_genus_multi.py                         # -> genomes_g100.tsv/.json
# below the proxy floor, with the UniProt reviewed-protein count fetched per candidate (57 more candidates):
DGF_SP_FLOOR=8 $VENV $HG/select_genus_extra.py          # -> new_candidates.tsv, taxids_new.tsv
```
`select_genus_extra.py` fetches each candidate's **species-subtree** reviewed-protein count from UniProt (serially),
because the exact-taxid proxy in `all_ox.txt` undercounts multi-strain species by 3x or more, so well-studied
species with a low proxy can still reach >=20 verified starts. Both scripts read `data/heldout_g100/ref/`
(`DGF_G100_REF`): `asm_refrep.tsv` (rows of NCBI's RefSeq assembly summary, reference and representative genomes) and
`all_ox.txt` (the taxon ID of every reviewed UniProt entry, one per line), as downloaded in August 2026.

## 2. Download genomes (FASTA + RefSeq GFF), verified
```bash
bash $HG/fetch_genus.sh                                 # step 1's genomes_g100.tsv (into code/heldout_g100/genomes_genus/)
NAMES="<name1> <name2> ..." bash $HG/fetch_new.sh       # additional candidates (into code/heldout_g100/genomes/; never deletes)
```
`fetch_genus.sh` reads `genomes_g100.tsv` and replaces `genomes_genus/` on every run; `fetch_new.sh` reads
`new_candidates.tsv`. Both scripts write next to themselves; every later step reads `data/heldout_g100/genomes/`,
so copy the downloads there (`-n`: existing files are kept):
```bash
mkdir -p $DATA/genomes
for d in genomes_genus genomes; do cp -n $HG/$d/*.fasta $HG/$d/*.gff $DATA/genomes/; done
```
Both scripts then check the downloads and only report problems; they remove nothing. They check that the genus in
the FASTA header matches the file name and that the GFF has >=100 CDS, and print the distribution of translation
tables without filtering on it. `fetch_genus.sh` also lists genomes with identical FASTA content (md5). The last six
panel genomes (one per novel genus, highest verified coverage) are vibrio_cholerae, staphylococcus_haemolyticus,
pseudomonas_protegens_cha0, neisseria_meningitidis, rhodopseudomonas_palustris and trichormus_variabilis_0441.

## 3. Build the Swiss-Prot verified-start ground truth
The panel's ground truth was built in three batches (each a `name<TAB>taxid<TAB>species_taxid` file, `DGF_TAXIDS`,
required) into two caches:
```bash
B="$VENV $HG/build_sp_heldout.py --workers 8 --threads 2"   # -> $DGF_SPGFF/*.gff (additive)
DGF_FORCE_CPU_ORF=1 DGF_SP_CACHE=$DATA/sp_cache     DGF_TAXIDS=$HG/taxids_g100.tsv  $B  # step 1's 116-genome pool
DGF_FORCE_CPU_ORF=1 DGF_SP_CACHE=$DATA/sp_cache     DGF_TAXIDS=$HG/taxids_new.tsv   $B  # the select_genus_extra.py expansion (26 of 57 in the cache)
DGF_FORCE_CPU_ORF=1 DGF_SP_CACHE=$DATA/sp_cache_new DGF_TAXIDS=$HG/taxids_top14.tsv $B  # the last additions
```
Downloads the species' reviewed Swiss-Prot proteins, aligns them with tblastn (`-db_gencode 11`) and keeps full-length
hits of >=98% identity whose implied ORF is enumerated by `gene_finder`; these give the verified (start, stop, strand)
N-termini. `DGF_FORCE_CPU_ORF=1` uses the NumPy ORF backend, so the build can run next to a GPU job. Of the 100 panel
genomes, 94 come from `taxids_g100.tsv` (cache `sp_cache/`) and 6 from `taxids_top14.tsv` (cache `sp_cache_new/`;
`pe_stratify_g100.py` reads both caches). Always set `DGF_SP_CACHE`: its default is the script's
own directory, so the downloads and BLAST databases would land in `code/heldout_g100/` (as would the genomes and
GFFs, if `DGF_EVAL_DIR` / `DGF_SPGFF` were not exported as above).

## 4. Score the 9 callers (predictions cached per genome; re-runs skip cached genomes)
```bash
cd $PAPER/code/producers
# the six classical callers (NEW6 = a directory holding the genomes to score):
NEW6=<genome dir>
DGF_EVAL_DIR=$NEW6 $VENV run_heldout_all.py --tools "Prodigal single" "Prodigal meta" \
    Glimmer3 FragGeneScan GeneMarkS2 MetaGeneMark2
DGF_EVAL_DIR=$NEW6 $VENV run_heldout_all.py --tools Balrog     # conda env balrog2, GPU
# GeneLM (GPU; resumable, one cached prediction per genome in $DGF_OUTDIR/genelm_cache/):
$VENV run_genelm_full.py                               # every genome of $DGF_EVAL_DIR -> genelm_full.json
# the genomes GeneLM failed on, re-run with IUPAC ambiguity codes replaced by A (coordinates unchanged):
$VENV $HG/sanitize_genelm_g100.py <name1> <name2> ...
```
DGF: `measure_reranker_all.py` writes the released model's re-ranked engine calls to `preds_cache/DGF_cl1_edge_gbm`;
the steps below read them from a copy of that directory, `preds_cache/DGF_cl1` (`REPRODUCE.md`, "Re-running the
measurements", gives the command).

## 5. Compute the tables and supporting analyses
```bash
$VENV $HG/compute_g100.py            # sp_panel_g100.json + adjudication_g100.json (start F1 + adjudication)
$VENV $HG/compute_refseq_g100.py     # refseq_g100.json (RefSeq exact match, all 9 callers)
bash $HG/analyze_g100.sh             # syncs the GeneLM cache; build_figure_data + bootstrap_ci_g100 + pe_stratify_g100
$VENV $HG/compute_micro_sd_g100.py   # micro_sd_g100.json (bootstrap s.d. of pooled F1 -> table +/- cells)
```

## 6. Paper artifacts
```bash
# one pass: numbers_genus.tex + tab_gene_sets.tex + tab_verified_starts_short.tex + tab_ecocyc_short.tex +
# tab_pe1_starts.tex (the *_short file names are derived from DGF_TAB2_OUT / DGF_TAB_ECO_OUT by adding "_short")
DGF_TEX_OUT=$PAPER/paper/numbers_genus.tex DGF_TAB1_OUT=$PAPER/paper/tab_gene_sets.tex \
  DGF_TAB2_OUT=$PAPER/paper/tab_verified_starts.tex \
  $VENV $HG/make_paper_genus.py
$VENV $HG/render_genus_figs.py                    # pr_supp_genus
$VENV $HG/gen_manifests.py                        # test-panel CSV manifests -> manifests/
```
Steps 5 and 6 are what `bash $HG/reproduce_paper_g100.sh` runs (plus the cached baseline pass for `pr_supp_genus`).

## Result JSONs (in `data/heldout_g100/out/`)
| file | producer | contents |
|---|---|---|
| `sp_panel_g100.json` | compute_g100.py | verified start F1 per caller (100-genome panel) |
| `adjudication_g100.json` | compute_g100.py | DGF-vs-rival same-stop/different-start adjudication |
| `refseq_g100.json` | compute_refseq_g100.py | RefSeq exact-match P/R/F1 micro+macro, 9 callers |
| `figure_data.json` | build_figure_data.py | per-genome refseq_f1 + (det,exact,verified) per caller |
| `bootstrap_ci_g100.json` | bootstrap_ci_g100.py | macro-F1 CIs, paired diffs, Wilcoxon, win-count binomial, Holm |
| `pe_stratification_g100.json` | pe_stratify_g100.py | start F1 by Swiss-Prot PE tier (PE=1/PE<=2/all mapped), per genome |
| `micro_sd_g100.json` | compute_micro_sd_g100.py | bootstrap s.d. of pooled (micro) F1 -> table +/- cells |
| `roc.json` | `rerun_gbm_producers.py --stage roc` | DGF detection ROC/AP against RefSeq |

## Manifests (`manifests/`)
`training_genomes.csv`, `training_genera.csv`, `test_genus_disjoint_100.csv`,
`test_genus_disjoint_table4_excluded.csv` (written by `gen_manifests.py`) and `test_species_100.csv` - each test row
carries `genus` and `genus_in_training`. `gen_manifests.py` rewrites only the two test-panel files by default; the
training files are committed records of every genome set of the project (1,204 genomes) and are rebuilt only with
`--rebuild-training`, which needs all of those sets in `$DGF_WORK` (the 684 training and 98 development genomes
alone give a shorter list). `test_species_100.csv` is a fixed record of a species-disjoint 100-genome panel that the
paper does not report, not written by `gen_manifests.py`; `genus_audit.py` compares the genus panel with it.
