#!/usr/bin/env bash
# Install GeneLM (run-as-script) into a venv inside its checkout under $DGF_EXTERNAL/GeneLM (code/paths.py).
# Clones it if missing and checks out commit f05cabf (GENELM_COMMIT overrides); safe to re-run. Weights are
# downloaded at the first run. Callers find it via DGF_GENELM_DIR (default $DGF_EXTERNAL/GeneLM/run-as-script).
set -euo pipefail
GENELM_HOME="${DGF_EXTERNAL:-$(cd "$(dirname "$0")/../.." && pwd)/external}/GeneLM"
GENELM_COMMIT="${GENELM_COMMIT:-f05cabf}"
if [ ! -e "$GENELM_HOME" ]; then
  echo "[genelm] cloning GeneLM into $GENELM_HOME..."
  git clone -q https://github.com/Bioinformatics-UM6P/GeneLM "$GENELM_HOME"
fi
if [ -d "$GENELM_HOME/.git" ]; then
  git -C "$GENELM_HOME" checkout -q "$GENELM_COMMIT"
  echo "[genelm] GeneLM at commit $(git -C "$GENELM_HOME" rev-parse --short HEAD)"
else
  echo "[genelm] WARNING: $GENELM_HOME is not a git checkout: commit $GENELM_COMMIT not checked"
fi
cd "$GENELM_HOME/run-as-script"

if [ ! -d .genelm_env ]; then
  python3 -m venv .genelm_env
fi
# shellcheck disable=SC1091
source .genelm_env/bin/activate
python -m pip install -q --upgrade pip
echo "[genelm] installing requirements (torch/transformers/orfipy/biopython)..."
python -m pip install -r genelm/requirements.txt
echo "[genelm] versions:"
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
PY
echo "[genelm] smoke test on tiny fasta (CPU, downloads weights)..."
python run_single.py --in_fasta smoke-test/sequence_tiny.fasta --format GFF --device cpu \
  --out_dir __files__/results --filename smoke_result || { echo "[genelm] SMOKE FAILED"; exit 1; }
echo "[genelm] smoke GFF head:"; head -5 __files__/results/smoke_result.gff 2>/dev/null || true
echo "[genelm] INSTALL OK"
