#!/usr/bin/env bash
# Analysis chain of the 100-genome genus-disjoint panel from the caches: GeneLM cache sync, figure_data.json,
# bootstrap CIs, PE stratification. Called by reproduce_paper_g100.sh (stage 2). Paths: DGF_DATA_G100 / DGF_VENV.
set -eu
HG="$(cd "$(dirname "$0")" && pwd)"
CODE="$(cd "$HG/.." && pwd)"
DATA="${DGF_DATA_G100:-$(cd "$HG/../.." && pwd)/data/heldout_g100}"
# shellcheck source=_run.sh
. "$HG/_run.sh"
export DGF_EVAL_DIR="$DATA/genomes" DGF_SPGFF="$DATA/sp_gff" DGF_OUTDIR="$DATA/out"

# 1. sync the GeneLM cache -> preds_cache/GeneLM
sync_genelm "$DATA"

echo "=== 2. build_figure_data (per-genome master cache) ==="
run "$CODE/producers/build_figure_data.py"

echo "=== 3. bootstrap CIs / paired tests (100) ==="
run "$HG/bootstrap_ci_g100.py"

echo "=== 4. PE-level stratification (100) ==="
run "$HG/pe_stratify_g100.py"

echo "=== ANALYZE_G100_DONE $(date) ==="
