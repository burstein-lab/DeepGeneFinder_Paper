#!/usr/bin/env bash
# Regenerate every genus-disjoint 100-genome paper artifact (tables, numbers_genus, figures, stats, manifests) from
# the cached predictions in data/heldout_g100/out. No GPU, no network; called by build.sh (stage 3).
# Needs DGF_REPO (gene_finder) and DGF_VENV (code/paths.py); the raw pipeline is in code/REPRODUCE_G100.md.
set -eu
HG="$(cd "$(dirname "$0")" && pwd)"
DATA="${DGF_DATA_G100:-$(cd "$HG/../.." && pwd)/data/heldout_g100}"   # <this repository>/data/heldout_g100
PAPER="$(cd "$HG/../.." && pwd)"             # this repository
# shellcheck source=_run.sh
. "$HG/_run.sh"                              # VENV, run, sync_genelm
export DGF_EVAL_DIR="$DATA/genomes" DGF_SPGFF="$DATA/sp_gff" DGF_OUTDIR="$DATA/out"
export DGF_PRODUCERS="$PAPER/code/producers"   # compute_g100 imports run_heldout_all from here

# Every stage hard-fails (run).

sync_genelm "$DATA"                          # preds_cache/GeneLM, read by build_figure_data + pe_stratify_g100

echo "### [1/4] core tables (from preds_cache) ###"
run "$HG/compute_g100.py"                 # sp_panel_g100.json + adjudication_g100.json
run "$HG/compute_refseq_g100.py"          # refseq_g100.json

echo "### [2/4] supporting analyses ###"
# per-genome figure data, bootstrap CIs and PE stratification
bash "$HG/analyze_g100.sh"
run "$HG/compute_micro_sd_g100.py"        # micro_sd_g100.json (bootstrap s.d. of pooled F1 for tables)
# baseline AP / PR curves from the cache, for pr_supp; captured first so grep cannot mask a failure
bl_out="$(DGF_EVAL_DIR="$DATA/panel100" "$VENV" "$PAPER/code/producers/run_heldout_all.py" \
  --tools "Prodigal single" "Prodigal meta" Glimmer3 FragGeneScan GeneMarkS2 MetaGeneMark2 Balrog --jobs 8 \
  2>&1)" || { echo "FAILED: run_heldout_all.py (genus baselines)" >&2; printf '%s\n' "$bl_out" | tail -15 >&2; exit 1; }
printf '%s\n' "$bl_out" | grep -E "^  == " | grep -v "No CDS" || true

echo "### [3/4] paper artifacts ###"
DGF_TEX_OUT="$PAPER/paper/numbers_genus.tex" DGF_TAB1_OUT="$PAPER/paper/tab_gene_sets.tex" \
  DGF_TAB2_OUT="$PAPER/paper/tab_verified_starts.tex" \
  run "$HG/make_paper_genus.py"          # numbers_genus + tab_gene_sets + the *_short tables (one pass)
run "$HG/render_genus_figs.py"           # figures/pr_supp_genus.*
run "$HG/gen_manifests.py"               # manifests/test_genus_disjoint_*.csv (training CSVs: committed)

echo "### [4/4] done -- artifacts regenerated under $PAPER ###"
echo "  tables:  numbers_genus.tex, tab_gene_sets.tex, tab_verified_starts_short.tex, tab_ecocyc_short.tex, tab_pe1_starts.tex"
echo "  figure:  figures/pr_supp_genus.pdf"
echo "  data:    data/heldout_g100/out/*.json ; manifests/test_genus_disjoint_*.csv"
