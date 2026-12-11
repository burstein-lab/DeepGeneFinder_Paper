#!/usr/bin/env bash
# Create the conda env 'balrog2' (Python 3.10, bioconda balrog + mmseqs2, numpy 1.26, CPU torch 2.2) used by the
# paper's Balrog runs ($DGF_CONDA/envs/balrog2/bin, default ~/miniconda3). Needs Miniconda.
set -uo pipefail
MC="${DGF_CONDA:-$HOME/miniconda3}"
source "$MC/etc/profile.d/conda.sh"
conda env remove -n balrog2 -y >/dev/null 2>&1
echo "[balrog2] conda: python3.10 + balrog + numpy<2 + mmseqs2..."
conda create -n balrog2 -y --override-channels -c conda-forge -c bioconda \
  "python=3.10" balrog mmseqs2 "numpy=1.26.*" 2>&1 | tail -4
echo "[balrog2] pip torch cpu..."
"$MC"/envs/balrog2/bin/pip install -q "torch==2.2.*" --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -3
"$MC"/envs/balrog2/bin/python -c "import numpy,torch;print('OK numpy',numpy.__version__,'torch',torch.__version__)" 2>&1 | tail -2
echo "[balrog2] DONE"
