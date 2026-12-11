# Sourced by reproduce_paper_g100.sh and analyze_g100.sh: the shared Python interpreter and the stage runner.
#   run <script> [args]    run a stage with $VENV; a non-zero exit (checked before filtering output) aborts the caller
VENV="${DGF_VENV:-python3}"   # the Python interpreter (code/paths.py)
_RUN_FILTER="No CDS|UserWarning|warnings.warn"

run() {
  echo "== $* =="
  local out st=0
  out="$("$VENV" "$@" 2>&1)" || st=$?   # `|| st=$?` keeps set -e from aborting before the message
  printf '%s\n' "$out" | grep -vE "$_RUN_FILTER" || true
  [ $st -eq 0 ] || { echo "FAILED (exit $st): $*" >&2; exit $st; }
}

# sync_genelm <data_g100>: copy out/genelm_cache into out/preds_cache/GeneLM; fails if the cache is missing.
sync_genelm() {
  local data="$1" n
  mkdir -p "$data/out/preds_cache/GeneLM"
  n=$(find "$data/out/genelm_cache" -maxdepth 1 -name '*.tsv' 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || { echo "FAILED: no GeneLM cache under $data/out/genelm_cache" >&2; exit 1; }
  cp -f "$data"/out/genelm_cache/*.tsv "$data/out/preds_cache/GeneLM/"
  echo "synced $n GeneLM files -> preds_cache/GeneLM"
}
