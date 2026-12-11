"""Python (bf16) vs C++/TensorRT (fp16) agreement of run_dgf.py's DGF calls on one dataset subset.

    python code/dgf_partial/compare_backends.py --dataset cami_gsa --strata "<1kb" \
        --py data/cami/calls/gsa/dgf_lean_cl1_edge_v3.npz --cpp data/dgf_partial/backend_check/cami_gsa_lt1kb/dgf_lean_cl1_edge_v3.npz
Writes JSON (--out): contigs with identical call sets, calls only in one backend (by kind), P0 / P1 / P2 F1 of both.
Call order within a contig is ignored for the set comparison, not for scoring.
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import callsio  # noqa: E402
import repo  # noqa: E402,F401
from gene_finder.evaluation import fragment_scoring as S  # noqa: E402


def subset(a):
    """-> (label, frags, gindex, selected indices)."""
    sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "cami"))
    import cami_common as CC
    cset = a.dataset.split("_", 1)[1]
    frs = CC.load_frags(cset)
    want = set(a.strata.split(",")) if a.strata else None
    sel = [i for i, f in enumerate(frs) if want is None or CC.stratum(f["f1"]) in want]
    gi = {f["name"]: S.GeneIndex({f["name"]: f["genes"]}) for f in frs}
    return f"CAMI {cset} strata={a.strata or 'all'}", frs, gi, sel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True, choices=["cami_gsa", "cami_megahit"])
    ap.add_argument("--strata", help="CAMI: comma list of strata")
    ap.add_argument("--py", required=True)
    ap.add_argument("--cpp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    label, frs, gi, sel = subset(a)
    (cp, mp), (cc, mc) = callsio.load_calls(a.py), callsio.load_calls(a.cpp)
    assert len(cp) == len(cc) == len(frs), (len(cp), len(cc), len(frs))
    same, only_py, only_cpp, n_py, n_cpp = 0, Counter(), Counter(), Counter(), Counter()
    diff_examples = []
    for i in sel:
        a_, b_ = set(cp[i]), set(cc[i])
        n_py.update(x[3] for x in cp[i])
        n_cpp.update(x[3] for x in cc[i])
        if a_ == b_:
            same += 1
            continue
        only_py.update(x[3] for x in a_ - b_)
        only_cpp.update(x[3] for x in b_ - a_)
        if len(diff_examples) < 20:
            diff_examples.append(dict(contig=frs[i].get("name", i), length=frs[i]["f1"] - frs[i].get("f0", 0),
                                      only_py=sorted(a_ - b_), only_cpp=sorted(b_ - a_)))
    sub = [frs[i] for i in sel]
    sp = S.score(sub, [cp[i] for i in sel], gi)
    sc = S.score(sub, [cc[i] for i in sel], gi)
    res = dict(
        subset=label, n_contigs=len(sel), contigs_identical=same, contigs_differ=len(sel) - same,
        calls_py=dict(n_py, total=sum(n_py.values())), calls_cpp=dict(n_cpp, total=sum(n_cpp.values())),
        only_py=dict(only_py, total=sum(only_py.values())), only_cpp=dict(only_cpp, total=sum(only_cpp.values())),
        F1={p: dict(py=sp[p]["F1"], cpp=sc[p]["F1"], d=sc[p]["F1"] - sp[p]["F1"]) for p in ("P0", "P1", "P2")},
        py=dict(file=os.path.relpath(os.path.abspath(a.py), PAPER_ROOT), model=mp.get("model"), backend=mp.get("backend")),
        cpp=dict(file=os.path.relpath(os.path.abspath(a.cpp), PAPER_ROOT), model=mc.get("model"),
                 backend=mc.get("backend"), engine=mc.get("engine"), cpp_reranker=mc.get("cpp_reranker")),
        diff_examples=diff_examples)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "diff_examples"}, indent=1))


if __name__ == "__main__":
    main()
