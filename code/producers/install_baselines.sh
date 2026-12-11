#!/usr/bin/env bash
# User-level install of Glimmer3 + FragGeneScan in conda env 'dgfbase' (Miniconda + bioconda, no sudo).
# ELPH 1.0.1 (Glimmer3's motif step) is not in bioconda: build it from the CBCB source release and copy the `elph`
# binary into $DGF_CONDA/envs/dgfbase/bin. Balrog: install_balrog2.sh.
set -uo pipefail
cd "$HOME"
MC="${DGF_CONDA:-$HOME/miniconda3}"
if [ ! -x "$MC/bin/conda" ]; then
  echo "[install] downloading Miniconda..."
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$MC"
fi
source "$MC/etc/profile.d/conda.sh"
conda config --set always_yes yes >/dev/null 2>&1
echo "[install] creating dgfbase (glimmer + fraggenescan)..."
conda create -n dgfbase --override-channels -c conda-forge -c bioconda glimmer fraggenescan 2>&1 | tail -5
echo "[install] dgfbase done. binaries:"
ls "$MC/envs/dgfbase/bin" 2>/dev/null | grep -iE "glimmer|build-icm|long-orfs|FragGeneScan|run_Frag" \
  || echo "  (no Glimmer3/FragGeneScan binaries found: check the conda output above)"
echo "[install] DONE"
