#!/usr/bin/env bash
# Build the paper PDFs (manuscript, Supplementary Information, display items) from the committed result JSONs and
# cached calls: regenerate every input .tex, figure, Source Data and Supplementary Data 1, then run LaTeX.
# No GPU, no network. Needs DGF_VENV and DGF_REPO (code/paths.py) and the data archive unpacked into data/ (DATA.md).
#
#   bash build.sh            # everything (~30 min on a CPU)
#   bash build.sh --fast     # skip the CAMI II re-score (~20 min): use the committed result JSONs
#
# Each stage reads only what the stages above it wrote.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
FAST=0
[ "${1:-}" = "--fast" ] && FAST=1
VENV="${DGF_VENV:-python3}"
export DGF_VENV="$VENV"
py() { "$VENV" "$@" >/dev/null; }
skip() { echo "  SKIPPED: $* (the committed output is used)"; }

# Optional: parameter counts of the speed variants (variant_params.json, read by code/cami/build_tables.py).
echo "[1/7] parameter counts, CAMI II tables"
MODELS="${DGF_MODELS:-${DGF_REPO:-$HERE/../DeepGeneFinder}/models/genemodel}"
if [ -f "$MODELS/lean_cl1_edge_fast_c004w16.pt" ] && [ -f "$MODELS/lean_cl1_edge_fast_c048.pt" ] \
   && [ -d "$HERE/data/cami/work/balrog_tmp" ] \
   && [ -x "${DGF_GENELM_DIR:-${DGF_EXTERNAL:-$HERE/external}/GeneLM/run-as-script}/.genelm_env/bin/python" ]; then
  py code/producers/count_variant_params.py
else
  skip "count_variant_params.py (needs the speed presets in \$DGF_MODELS, the GeneLM environment and the Balrog hub cache data/cami/work/balrog_tmp)"
fi
if [ $FAST -eq 0 ]; then
  for s in gsa megahit; do py code/cami/score_cami.py "$s"; done
  for s in gsa megahit; do py code/cami/score_cami.py "$s" --subset novel_genus; done
else
  skip "cami/score_cami.py (--fast)"
fi
py code/cami/build_tables.py

echo "[2/7] runtime profile stage table from the measured raw file"
py code/producers/run_runtime_profile.py

echo "[3/7] genus panel: tables, numbers_genus, figures, manifests from the caches"
bash code/heldout_g100/reproduce_paper_g100.sh >/dev/null

echo "[4/7] macros from the result JSONs"
py code/make_numbers.py                      # numbers.tex + numbers_article_gen.tex (make_numbers_article.py)
py code/make_window_grid.py                  # numbers_windowgrid.tex
py code/make_gpu_projection.py               # numbers_gpuproj.tex, gpu_projection.json
py code/archaea/make_archaea_f1.py           # numbers_archaea_f1.tex
py code/archaea/make_ed_table.py             # tab_aoa_ed_short.tex + data/archaea/ed_table4/
py code/ablation_studies/check_results.py    # check: window_grid.json against the run records

echo "[5/7] figures"
py code/diagrams/make_fig1_v7.py             # Fig. 1 (reads paper/numbers.tex)
py code/figures/fig_mechanism.py --short     # Fig. 3: mechanism_short
py code/figures/fig_mechanism.py             # Extended Data Fig. 6: mechanism_ed
py code/figures/fig_megahit.py --short       # Fig. 2: megahit_p2_short
py code/figures/fig_ablation_ab.py           # Extended Data Fig. 1a: ablation_ed_ab
py code/figures/fig_ablation_ed.py           # Extended Data Fig. 1b: ablation_ed
py code/figures/fig_runtime_ed.py            # runtime_ed.json (Source Data; no figure)
py code/figures/fig_runtime_ed.py --megahit-only   # Extended Data Fig. 4: runtime_ed_mh
py code/figures/fig_pr_ed.py                 # Extended Data Fig. 5: pr_ed
py code/figures/fig_cami_length_ed.py        # Extended Data Fig. 3: cami_length_ed

echo "[6/7] Source Data and Supplementary Data 1"
py code/make_source_data_short.py            # paper/source_data_short/SourceData_*.xlsx
py code/make_genome_sets.py                  # data/supp/Supplementary_Data_1_genome_sets.{csv,xlsx}

echo "[7/7] LaTeX: manuscript, Supplementary Information, display items (pdflatex, bibtex, xr-hyper cross-references)"
# Each document reads the other's .aux (xr-hyper), so they are compiled alternately.
cd paper
M=DGF; SUP=${M}_Supplementary; DI=${M}_DisplayItems
for d in $M $SUP; do pdflatex -interaction=nonstopmode $d.tex >/dev/null || true; done
# bibtex exits non-zero on warnings; the final pdflatex pass below is the real check.
bibtex $M >/dev/null 2>&1 || true   # only the manuscript has a bibliography
for d in $M $SUP $DI $M $SUP $DI; do pdflatex -interaction=nonstopmode $d.tex >/dev/null || true; done
for d in $M $SUP $DI; do
  [ -f $d.pdf ] || { echo "FAILED: no paper/$d.pdf (see paper/$d.log)" >&2; exit 1; }
  if grep -E "Citation .* undefined|Reference .* undefined|There were undefined|^! " $d.log >&2; then
    echo "FAILED: errors or undefined citations / references in the final pdflatex pass (paper/$d.log)" >&2
    exit 1
  fi
done
cd "$HERE"
bash verify_build.sh --record-pdf   # records the PDF inputs in paper/.pdf_inputs.sha256
for d in $M $SUP $DI; do echo "done -> paper/$d.pdf ($(pdfinfo paper/$d.pdf 2>/dev/null | awk '/Pages/{print $2}') pages)"; done
