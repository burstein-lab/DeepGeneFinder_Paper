"""Which DGF calls the CAMI II tables report, by calls key (``<key>_<variant>.npz``, written by run_dgf.py).

To swap the model, run run_dgf.py with the new checkpoint and bundle, point FINAL at its key and rebuild.
"""
# the released model lean_cl1_edge and its partial-gene (v3) bundle
FINAL = "dgf_lean_cl1_edge"
