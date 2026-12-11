#!/usr/bin/env bash
# Verify build.sh: every generated paper input must be regenerated and byte-identical to the baseline in
# .verify_baseline/, and the tracked PDFs must match the current content of all their inputs.
#
#   bash verify_build.sh --baseline   # record the current generated files as the expected output
#   bash verify_build.sh [--fast]     # rebuild (build.sh [--fast]) and compare; --fast skips FAST_ONLY below
#   bash verify_build.sh --pdf        # only check that the three PDFs are fresh (no rebuild; run before committing them)
#   bash verify_build.sh --record-pdf # (build.sh, after LaTeX) write paper/.pdf_inputs.sha256
#
# --pdf compares the PDFs and all their inputs with the sha256 record of paper/.pdf_inputs.sha256 (not mtimes).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
# the generated \input files of the three documents
FILES="paper/numbers.tex paper/numbers_article_gen.tex paper/numbers_genus.tex"
FILES="$FILES paper/numbers_windowgrid.tex paper/numbers_archaea_f1.tex paper/numbers_gpuproj.tex"
FILES="$FILES paper/tab_aoa_ed_short.tex paper/tab_ecocyc_short.tex paper/tab_gene_sets.tex paper/tab_pe1_starts.tex"
FILES="$FILES paper/tab_verified_starts_short.tex data/cami/tab_cami_main_tp.tex data/cami/tab_cami_resources.tex"
FILES="$FILES data/cami/tab_cami_cut.tex"
# staged outputs the tables and figures are drawn from (build.sh stages 1 and 2)
FILES="$FILES data/cami/cami_p012.json data/cami/runtime.json"
FILES="$FILES data/cami/results/gsa_novel_genus.json data/cami/results/megahit_novel_genus.json"
FILES="$FILES data/species_out/runtime_profile.json data/supp/Supplementary_Data_1_genome_sets.csv"
# the \includegraphics'd figures (PNG: byte-reproducible; their PDF/SVG carry the render time) and the drawn values
FILES="$FILES paper/figures/pr_supp_genus.png paper/figures/mechanism_short.png paper/figures/mechanism_ed.png"
FILES="$FILES paper/figures/megahit_p2_short.png paper/figures/ablation_ed_ab.png paper/figures/ablation_ed.png"
FILES="$FILES paper/figures/runtime_ed_mh.png paper/figures/pr_ed.png paper/figures/cami_length_ed.png"
FILES="$FILES paper/figures/ablation_ed.json paper/figures/cami_length_ed.json paper/figures/megahit_p2_short.json"
FILES="$FILES paper/figures/runtime_ed_mh.json paper/diagrams/fig1_method_v7.svg"
BASE="$HERE/.verify_baseline"
# written only by the re-score that build.sh --fast skips
FAST_ONLY="data/cami/results/gsa_novel_genus.json data/cami/results/megahit_novel_genus.json"

# the PDFs' inputs: the documents, references.bib and everything they \input / \includegraphics (sorted)
DOCS="paper/DGF paper/DGF_Supplementary paper/DGF_DisplayItems"
PDFS=$(for d in $DOCS; do echo "$d.pdf"; done)
PDF_MANIFEST=paper/.pdf_inputs.sha256
pdf_deps() {
  local tex
  { echo paper/references.bib
    for tex in $(for d in $DOCS; do echo "$d.tex"; done); do
      echo "$tex"
      grep -v '^[[:space:]]*%' "$tex" | grep -oE '\\input\{[^}]+\}' | sed -E 's/\\input\{([^}]+)\}/paper\/\1.tex/'
      grep -v '^[[:space:]]*%' "$tex" | grep -oE '\\includegraphics(\[[^]]*\])?\{[^}]+\}' | sed -E 's/.*\{([^}]+)\}/paper\/\1/'
    done
    grep -oE '\\input\{[^}]+\}' paper/numbers_article.tex | sed -E 's/\\input\{([^}]+)\}/paper\/\1.tex/'; } | sort -u
}

# --record-pdf: sha256 of every input + the PDFs (build.sh calls this right after compiling them).
pdf_record() {
  local deps f
  deps=$(pdf_deps)
  for f in $deps; do [ -f "$f" ] || { echo "  PDF input missing: $f" >&2; return 1; }; done
  sha256sum $deps $PDFS > "$PDF_MANIFEST"
  echo "  recorded $PDF_MANIFEST ($(echo "$deps" | wc -l) inputs + the PDFs)"
}

# PDF freshness: the PDFs and their current inputs must match the manifest written when they were built
pdf_fresh() {
  local bad=0 f want have
  for f in $PDFS; do [ -f "$f" ] || { echo "  PDF missing: $f"; return 1; }; done
  [ -f "$PDF_MANIFEST" ] || { echo "  no $PDF_MANIFEST (PDFs not built by build.sh)"; return 1; }
  want=$(awk '{print $2}' "$PDF_MANIFEST" | grep -vxF $(for f in $PDFS; do echo "-e $f"; done) | sort -u)
  have=$(pdf_deps)
  for f in $(comm -13 <(echo "$want") <(echo "$have")); do echo "  new PDF input not in the build record: $f"; bad=1; done
  for f in $(comm -23 <(echo "$want") <(echo "$have")); do echo "  PDF input no longer used: $f"; bad=1; done
  while IFS= read -r f; do
    [ -n "$f" ] && { echo "  changed since the PDF was built: ${f%: *}"; bad=1; }
  done < <(sha256sum -c --quiet "$PDF_MANIFEST" 2>/dev/null | grep -v '^sha256sum:')
  [ $bad -eq 0 ] && echo "  the three PDFs and all $(echo "$have" | wc -l) inputs match $PDF_MANIFEST"
  return $bad
}

if [ "${1:-}" = "--record-pdf" ]; then pdf_record; exit $?; fi
if [ "${1:-}" = "--pdf" ]; then pdf_fresh && echo "PDF FRESH" || { echo "PDF STALE: run bash build.sh"; exit 1; }; exit 0; fi

if [ "${1:-}" = "--baseline" ]; then
  mkdir -p "$BASE"; for f in $FILES; do mkdir -p "$BASE/$(dirname "$f")"; cp "$f" "$BASE/$f"; done
  echo "baseline recorded from the current working tree"; exit 0
fi

[ -d "$BASE" ] || { echo "no baseline: run 'bash verify_build.sh --baseline' first" >&2; exit 2; }
if [ "${1:-}" = "--fast" ]; then
  FILES=$(for f in $FILES; do case " $FAST_ONLY " in *" $f "*) ;; *) printf "%s " "$f";; esac; done)
  echo "  --fast: not checked (only the skipped re-score writes them): $FAST_ONLY"
fi
# figure PDFs whose PNG is checked above: freshness only (PDFs carry the render time)
FIG_PDFS=$(for f in $(pdf_deps | grep '\.pdf$'); do case " $FILES " in *" ${f%.pdf}.png "*) echo "$f";; esac; done)
for f in $FILES $FIG_PDFS; do touch -d "1 hour ago" "$f"; done      # so a skipped stage shows up as STALE
START=$(date +%s)
LOG=$(mktemp "${TMPDIR:-/tmp}/verify_build.XXXXXX.log")
bash build.sh "$@" >"$LOG" 2>&1 || { echo "BUILD FAILED - see $LOG"; tail -5 "$LOG"; exit 1; }

fail=0                                    # set outside $( ): an assignment in a subshell is lost
for f in $FILES; do
  m=$(stat -c %Y "$f")
  if [ "$m" -ge "$START" ]; then fresh=REGENERATED; else fresh=STALE; fail=1; fi
  if diff -q "$BASE/$f" "$f" >/dev/null; then same=identical; else same=DIFFERS; fail=1; fi
  printf "  %-46s %-12s %s\n" "$f" "$fresh" "$same"
done
for f in $FIG_PDFS; do
  if [ "$(stat -c %Y "$f")" -ge "$START" ]; then fresh=REGENERATED; else fresh=STALE; fail=1; fi
  printf "  %-46s %-12s %s\n" "$f" "$fresh" "(figure PDF: freshness only)"
done
pdf_fresh || fail=1
[ "$fail" -eq 0 ] && echo "VERIFIED: all regenerated and byte-identical" || echo "VERIFY FAILED"
exit $fail
