"""Put the code repo's ``gene_finder`` package on sys.path ($DGF_REPO, default ../DeepGeneFinder next to this repo).

The P0/P1/P2 scorer used from it is stdlib only, so the build stage needs no GPU, torch or genomes.
"""
import os
import sys

PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REPO = os.environ.get("DGF_REPO", os.path.join(os.path.dirname(PAPER_ROOT), "DeepGeneFinder"))
if REPO not in sys.path:
    sys.path.insert(1, REPO)
