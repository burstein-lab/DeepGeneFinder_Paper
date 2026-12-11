"""Build the candidate cache of the window grid (run_grid.py).

Per candidate: the up (126 bp before the start), start (30 bp), end (30 bp before the stop) and down (126 bp after the
stop) windows, GC1/GC2/GC3/log length and the RefSeq label. All annotated starts of the first 200 sorted ncbi_train_v3
genomes plus 8 random non-annotated candidates per positive (seed 0); contigs < 20 kb skipped. Writes
$DGF_ABLATION_CACHE/grid4_200g_np8.npz; needs the DeepGeneFinder package on PYTHONPATH.

    PYTHONPATH=$DGF_REPO python code/ablation_studies/window_grid/cache.py --genomes 200 --neg 8
"""
import argparse, glob, os, sys, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/ablation_studies/
from screen_lib import CACHE_DIR, TRAIN_DIR, _gather, feats, genome_candidates, load_ground_truth_gff, read_fasta  # noqa: E402

UP, HEAD, TAIL, DOWN = 126, 30, 30, 126


def windows4(fwd, rcv, n, cands):
    """Gather the up / start / end / down token windows of each (start, stop, strand) candidate."""
    cs = np.array(cands, dtype=np.int64); starts, stops, strands = cs[:, 0], cs[:, 1], cs[:, 2]
    fm, rm = strands == 1, strands == -1; N = len(cands)
    up = np.zeros((N, UP), np.uint8); st = np.zeros((N, HEAD), np.uint8)
    en = np.zeros((N, TAIL), np.uint8); dn = np.zeros((N, DOWN), np.uint8)
    up_off, st_off, en_off, dn_off = np.arange(-UP, 0), np.arange(0, HEAD), np.arange(-TAIL, 0), np.arange(0, DOWN)
    if fm.any():
        s, e = starts[fm], stops[fm]
        up[fm] = _gather(fwd, s, up_off); st[fm] = _gather(fwd, s, st_off)
        en[fm] = _gather(fwd, e, en_off); dn[fm] = _gather(fwd, e, dn_off)
    if rm.any():
        s_rc, e_rc = n - stops[rm], n - starts[rm]
        up[rm] = _gather(rcv, s_rc, up_off); st[rm] = _gather(rcv, s_rc, st_off)
        en[rm] = _gather(rcv, e_rc, en_off); dn[rm] = _gather(rcv, e_rc, dn_off)
    return up, st, en, dn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=int, default=200)
    ap.add_argument("--neg", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-dir", default=TRAIN_DIR)
    ap.add_argument("--out", default=os.path.join(CACHE_DIR, "grid4_200g_np8.npz"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    XU, XS, XE, XD, FV, Y = [], [], [], [], [], []
    fastas = sorted(glob.glob(f"{args.train_dir}/*.fasta"))[:args.genomes]
    for k, fa in enumerate(fastas):
        gff = fa.replace(".fasta", ".gff")
        if not os.path.exists(gff):
            continue
        gt = load_ground_truth_gff(gff)
        for _, seq in read_fasta(fa).items():
            if len(seq) < 20000:
                continue
            cands, fwd, rcv, n = genome_candidates(seq)
            pos = [c for c in cands if c in gt]; neg = [c for c in cands if c not in gt]
            if not pos:
                continue
            rng.shuffle(neg); cl = pos + neg[: args.neg * len(pos)]
            u, s, e, d = windows4(fwd, rcv, n, cl)
            XU.append(u); XS.append(s); XE.append(e); XD.append(d); FV.append(feats(cl, fwd, rcv, n))
            Y.extend(1 if c in gt else 0 for c in cl)
        if (k + 1) % 50 == 0:
            print(f"    cached {k+1}/{len(fastas)} genomes, {sum(len(a) for a in XU):,} candidates", flush=True)
    up, st, en, dn = map(np.concatenate, (XU, XS, XE, XD))
    fv = np.concatenate(FV); y = np.array(Y, np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, up=up, st=st, en=en, dn=dn, fv=fv, y=y)
    print(f"  grid4 cache {args.out}: {len(y):,} cands, pos {int(y.sum()):,} ({y.mean():.1%}), "
          f"{(up.nbytes+st.nbytes+en.nbytes+dn.nbytes)/1e9:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
