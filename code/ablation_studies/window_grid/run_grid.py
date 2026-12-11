"""Extended Data Fig. 1a: equal-budget screen of all 15 combinations of the four encoder windows.

Windows: up (126 bp), start (30 bp), end (30 bp), down (126 bp). Each combination is a GridModel trained from scratch
on the same 4,000,000 cached candidates; one start per stop, WIS (30 bp), length thresholds tuned on 16 held-out
training genomes, exact-match micro-F1 on the first 40 ncbi_eval_v3 genomes. Training is not seeded, so a rerun
matches to run noise. Needs a GPU, DeepGeneFinder on PYTHONPATH and the cache.py cache in $DGF_ABLATION_CACHE.

    PYTHONPATH=$DGF_REPO python code/ablation_studies/window_grid/run_grid.py --compile [--only up+start ...] [--out res.json]
"""
import argparse, glob, itertools, json, os, sys, time, numpy as np, torch, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/ablation_studies/
from gene_finder.inference.post_processing.wis import apply_wis  # noqa: E402
from screen_lib import (  # noqa: E402
    CACHE_DIR, EVAL_DIR, EMA, Focal, TRAIN_DIR, _len_bin, feats, genome_candidates, load_ground_truth_gff,
    read_fasta, tune_length_cond,
)
from screen_models import GridModel  # noqa: E402
from window_grid.cache import windows4  # noqa: E402

BUDGET = 30  # WIS overlap budget (bp)
CACHE = os.path.join(CACHE_DIR, "grid4_200g_np8.npz")
@torch.inference_mode()
def score_genome(m, dev, seq):
    cands, fwd, rcv, n = genome_candidates(seq)
    if not cands:
        return None
    u, s, e, d = windows4(fwd, rcv, n, cands); fv = feats(cands, fwd, rcv, n)
    out = []
    for i in range(0, len(cands), 8192):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(torch.from_numpy(u[i:i+8192]).long().to(dev), torch.from_numpy(s[i:i+8192]).long().to(dev),
                  torch.from_numpy(e[i:i+8192]).long().to(dev), torch.from_numpy(d[i:i+8192]).long().to(dev),
                  torch.from_numpy(fv[i:i+8192]).to(dev))
        out.append(torch.softmax(o.float(), 1)[:, 1].cpu())
    sc = torch.cat(out).numpy()
    best = {}
    for (a, b2, st), v in zip(cands, sc):
        k = (st, b2 if st == 1 else a)
        if k not in best or v > best[k][1]:
            best[k] = ((a, b2, st), float(v))
    return pd.DataFrame([{"start": c[0], "stop": c[1], "strand": c[2], "score": v, "length": c[1]-c[0]}
                         for c, v in best.values()])


def _wis(df):
    keep = apply_wis(df.start.to_numpy(), df.stop.to_numpy(), df.score.to_numpy(),
                     df.get("contig", pd.Series(np.zeros(len(df), int))).to_numpy(), df.strand.to_numpy(),
                     overlap_budget=BUDGET, weight_fn="score_x_length", cross_strand=True)
    return df[keep]


def evaluate(m, dev, test_genomes):
    tf = sorted(glob.glob(f"{TRAIN_DIR}/*.fasta"))
    sv, gtv = [], set()
    for gi, fa in enumerate(tf[668:684], start=10000):
        gff = fa.replace(".fasta", ".gff")
        if not os.path.exists(gff):
            continue
        gtv |= {(gi, s, e, t) for (s, e, t) in load_ground_truth_gff(gff)}
        for seq in read_fasta(fa).values():
            if len(seq) < 20000:
                continue
            df = score_genome(m, dev, seq)
            if df is None:
                continue
            for r in _wis(df).itertuples():
                sv.append((gi, int(r.start), int(r.stop), int(r.strand), int(r.length), float(r.score)))
    thr = tune_length_cond(sv, gtv)
    pp, pg = set(), set()
    for gi, fa in enumerate(sorted(glob.glob(f"{EVAL_DIR}/*.fasta"))[:test_genomes]):
        gff = fa.replace(".fasta", ".gff")
        if not os.path.exists(gff):
            continue
        pg |= {(gi, s, e) for (s, e, _) in load_ground_truth_gff(gff)}
        recs = {r: s for r, s in read_fasta(fa).items() if len(s) >= 20000}
        dfs = []
        for ci, seq in enumerate(recs.values()):
            df = score_genome(m, dev, seq)
            if df is not None:
                df["contig"] = ci; dfs.append(df)
        if not dfs:
            continue
        for r in _wis(pd.concat(dfs, ignore_index=True)).itertuples():
            if r.score >= thr[_len_bin(int(r.length))]:
                pp.add((gi, int(r.start), int(r.stop)))
    tp = len(pp & pg); P = tp/len(pp) if pp else 0; R = tp/len(pg) if pg else 0
    return P, R, (2*P*R/(P+R) if P+R else 0)


def train_one(towers, data, dev, args):
    xu, xs, xe, xd, xfv, yt = data
    m = GridModel(towers=towers).to(dev)
    fwd = torch.compile(m) if args.compile else m
    crit = Focal(alpha=0.75, gamma=2.0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    ema = EMA(m, 0.999); N = len(yt)
    for ep in range(args.epochs):
        m.train(); perm = torch.randperm(N, device=dev)
        for i in range(0, N - args.batch + 1, args.batch):
            b = perm[i:i+args.batch]; opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(fwd(xu[b].long(), xs[b].long(), xe[b].long(), xd[b].long(), xfv[b]), yt[b])
            loss.backward(); opt.step(); ema.update(m)
        sched.step()
    m.load_state_dict(ema.shadow); m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--subsample", type=int, default=4000000)
    ap.add_argument("--test-genomes", type=int, default=40)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="combinations to run, e.g. up+start (default: all 15)")
    ap.add_argument("--out", default=None, help="write the results as JSON (updated after every combination)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    d = np.load(CACHE)
    up, st, en, dn, fv, y = d["up"], d["st"], d["en"], d["dn"], d["fv"], d["y"]
    if args.subsample and args.subsample < len(y):
        idx = np.random.default_rng(0).choice(len(y), args.subsample, replace=False)
        up, st, en, dn, fv, y = up[idx], st[idx], en[idx], dn[idx], fv[idx], y[idx]
    print(f"grid cache: {len(y):,} candidates, pos {y.mean():.1%}", flush=True)
    data = (torch.from_numpy(up).to(dev), torch.from_numpy(st).to(dev), torch.from_numpy(en).to(dev),
            torch.from_numpy(dn).to(dev), torch.from_numpy(fv).to(dev), torch.from_numpy(y).to(dev))

    T = ["up", "start", "end", "down"]
    perms = [c for r in (1, 2, 3, 4) for c in itertools.combinations(T, r)]
    if args.only:
        perms = [tuple(name.split("+")) for name in args.only]
    print(f"=== WINDOW GRID: {len(perms)} combinations, {args.epochs}ep / {len(y)//10**6}M / "
          f"{args.test_genomes}g (WIS{BUDGET}) ===", flush=True)
    results, res = [], {}
    for tw in perms:
        t0 = time.time()
        m = train_one(tw, data, dev, args)
        params = sum(p.numel() for p in m.parameters()) / 1e6
        P, R, F = evaluate(m, dev, args.test_genomes)
        results.append((tw, params, P, R, F))
        print(f"  {'+'.join(tw):20s} ({params:.2f}M) P/R/F1 = {P:.4f}/{R:.4f}/{F:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if args.out:
            res["+".join(tw)] = dict(params_M=round(params, 3), P=P, R=R, F1=F, seconds=round(time.time() - t0))
            json.dump(dict(protocol=f"{args.epochs} epochs / {len(y):,} candidates / {args.test_genomes} genomes / "
                                    f"WIS{BUDGET} (run_grid.py)", cache=os.path.basename(CACHE), results=res),
                      open(args.out, "w"), indent=1)
        del m; torch.cuda.empty_cache()
    print("\n=== GRID RESULTS (sorted by F1) ===", flush=True)
    for tw, pm, P, R, F in sorted(results, key=lambda x: -x[4]):
        print(f"  {'+'.join(tw):20s} {pm:.2f}M  F1={F:.4f}  (P {P:.4f} R {R:.4f})", flush=True)
    print("GRID_DONE", flush=True)


if __name__ == "__main__":
    main()
