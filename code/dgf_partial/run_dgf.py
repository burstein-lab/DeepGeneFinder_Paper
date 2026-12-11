"""DGF producer for the CAMI benchmark (GPU): write the per-contig calls that the build stages re-score.

    python code/dgf_partial/run_dgf.py --dataset cami_gsa \
        --ckpt "$DGF_MODELS/lean_cl1_edge.pt" --bundle data/dgf_partial/lean_cl1_edge
    python code/dgf_partial/run_dgf.py --dataset cami_gsa --backend cpp \
        --engine <rt_engines/.../model.singlepass.json> --bundle <assets dir of that model> --out-dir <dir>

Reads data/cami/<set>/frags.npz and data/cami/contigs/<set>.fa; writes data/cami/calls/<set>/<key>_<variant>.npz.
Variants: v0 = complete calls (best start per stop, WIS, length thresholds from the bundle, else the checkpoint);
v3 = v0 + partial genes from the v3 bundle (v3ref.py). The GBM re-ranker is off on both backends. Python scores in
bf16, C++ in TensorRT fp16 (~0.1% of calls differ); --strata changes the packing, which can move scores by ~1e-3.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import callsio  # noqa: E402
import repo  # noqa: E402,F401  (the code repo's gene_finder; $DGF_REPO)

KIND_FROM_PARTIAL = {(1, "00"): "c", (-1, "00"): "c", (1, "10"): "p5", (1, "01"): "p3", (-1, "01"): "p5",
                     (-1, "10"): "p3", (1, "11"): "p53", (-1, "11"): "p53"}


def rel(p):
    p = os.path.abspath(p)
    return os.path.relpath(p, PAPER_ROOT) if p.startswith(PAPER_ROOT + os.sep) else p


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- datasets
def datasets(a):
    """Yield (label, seqs, selected indices, out_dir, metadata)."""
    if a.dataset in ("cami_gsa", "cami_megahit"):
        sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "cami"))
        import cami_common as CC
        cset = a.dataset.split("_", 1)[1]
        frs = CC.load_frags(cset)
        fa = CC.contigs_fa(cset)
        if not os.path.exists(fa):
            raise SystemExit(f"{fa} missing: run code/cami/make_contigs.py {cset} first")
        S = CC.read_fasta(fa)
        seqs = [S[f["name"]] for f in frs]
        del S
        sel = list(range(len(frs)))
        if a.strata:
            want = set(a.strata.split(","))
            sel = [i for i, f in enumerate(frs) if CC.stratum(f["f1"]) in want]
        out = a.out_dir or CC.calls_dir(cset)
        yield f"CAMI {cset} ({len(sel)} contigs)", seqs, sel, out, dict(set=cset, strata=a.strata or "all")
    else:
        raise SystemExit(a.dataset)


# ------------------------------------------------------------------------------------------- calling
def thr_bins(a, bundle):
    side = None
    if a.ckpt:
        p = os.path.splitext(a.ckpt)[0] + ".thresholds.json"
        if os.path.exists(p):
            side = [float(t) for _, t in json.load(open(p))["length_threshold_bins"]]
    if bundle is not None:
        if side is not None and [round(x, 4) for x in side] != [round(x, 4) for x in bundle.thr_bins]:
            print(f"WARNING: bundle length thresholds {bundle.thr_bins} != checkpoint sidecar {side}; "
                  "using the bundle's (it was fitted with them)", flush=True)
        return list(bundle.thr_bins)
    if side is None:
        raise SystemExit("no length thresholds: give --bundle or a checkpoint with a .thresholds.json sidecar")
    return side


def call_python(a, seqs, sel, variants, bundle, thr):
    import torch
    import dgf_raw
    import v3ref
    raw = None
    if a.raw_from:
        z = np.load(a.raw_from, allow_pickle=False)
        Cs, Ps = callsio.untable4(z, "C", len(seqs)), callsio.untable4(z, "P", len(seqs))
        raw = {i: (Cs[i], Ps[i]) for i in sel}
    else:
        t0 = time.time()
        pl = dgf_raw.load_model(a.ckpt, torch.device(a.device))
        R = dgf_raw.score_seqs(pl, [seqs[i] for i in sel])
        del pl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raw = dict(zip(sel, R))
        print(f"  raw scores: {len(sel)} contigs, {time.time() - t0:.0f}s", flush=True)
    out = {v: [[] for _ in seqs] for v in variants}
    for i in sel:
        s = seqs[i]
        C, P3 = raw[i]
        C = np.asarray(C, np.float64).reshape(-1, 4)
        q = v3ref.Prepared(len(s), C, P3, thr)
        if "v0" in out:
            if len(q.C):
                em = q.C[:, 3].astype(np.float32) >= q.thr.astype(np.float32)
                out["v0"][i] = [(int(r[0]), int(r[1]), int(r[2]), "c") for r, k, m in zip(q.C, q.keep0, em) if k and m]
        if "v3" in out:
            out["v3"][i] = bundle.run_contig(s, C, P3, keep0=q.keep0)[0]
    return out, raw


def call_cpp(a, seqs, sel, variants):
    """Call with the C++/TensorRT engine: one dgf_infer run per variant."""
    exe = os.environ.get("DGF_INFER", os.path.join(repo.REPO, "gene_finder_cpp", "build", "dgf_infer"))
    if not os.path.exists(exe):
        raise SystemExit(f"dgf_infer not found at {exe} (set DGF_INFER)")
    if not a.engine:
        raise SystemExit("--backend cpp needs --engine <model.singlepass.json>")
    out = {v: [[] for _ in seqs] for v in variants}
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "contigs.fa")
        with open(fa, "w") as f:
            for i in sel:
                f.write(f">c{i}\n{seqs[i]}\n")
        for v in variants:
            gff = os.path.join(td, f"{v}.gff3")
            cmd = [exe, "-f", "gff3", "--genetic-code", "11"] + (["--no-gbm"] if a.cpp_reranker == "off" else [])
            if v == "v3":
                assets = a.bundle if os.path.isdir(a.bundle) else os.path.dirname(a.bundle)
                cmd += ["--partial-genes", "--partial-assets", assets]
            elif v != "v0":
                raise SystemExit(f"variant {v} has no C++ path")
            cmd += a.cpp_args.split() if a.cpp_args else []
            cmd += [fa, a.engine, gff]
            print("  " + " ".join(cmd), flush=True)
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/ (paths)
            import paths
            subprocess.run(cmd, check=True, env=paths.ld_env())  # $DGF_LD_LIBRARY_PATH (TensorRT, libthrift)
            for line in open(gff):
                if line[0] == "#" or not line.strip():
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) < 9 or p[2] not in ("CDS", "gene"):
                    continue
                st = -1 if p[6] == "-" else 1
                attrs = dict(kv.split("=", 1) for kv in p[8].split(";") if "=" in kv)
                out[v][int(p[0][1:])].append((int(p[3]) - 1, int(p[4]), st, KIND_FROM_PARTIAL[(st, attrs.get("partial", "00"))]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True, choices=["cami_gsa", "cami_megahit"])
    ap.add_argument("--ckpt", help="GeneModel checkpoint (python backend); its .thresholds.json sidecar is used for v0 "
                                   "when no --bundle is given")
    ap.add_argument("--bundle", help="v3 partial-gene bundle (v3_bundle.json, with its hexamer table next to it)")
    ap.add_argument("--variants", help="comma list of v0,v3 (default: v0,v3 with --bundle, else v0)")
    ap.add_argument("--key", help="output file prefix: <key>_<variant>.npz (default dgf_<model tag>; the build stages "
                                  "pick their DGF rows by key, see code/dgf_partial/dgf_rows.py)")
    ap.add_argument("--model-tag", help="model name recorded in the metadata / shown in the tables "
                                        "(default: checkpoint or engine file stem)")
    ap.add_argument("--backend", default="python", choices=["python", "cpp"])
    ap.add_argument("--engine", help="cpp backend: engine sidecar JSON")
    ap.add_argument("--cpp-args", default="", help="cpp backend: extra dgf_infer arguments")
    ap.add_argument("--cpp-reranker", default="off", choices=["off", "auto"],
                    help="cpp backend: off (default) passes --no-gbm = no GBM re-ranker, the Python path's method; auto = "
                         "the engine default (re-ranks contigs >= 100 kb)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--strata", help="CAMI: restrict to these contig-length strata, e.g. '<1kb' (test runs)")
    ap.add_argument("--out-dir", help="write here instead of the stage's calls directory")
    ap.add_argument("--save-raw", action="store_true", help="python: also save the raw scores (raw_<key>.npz, "
                                                            "git-ignored) so the bundle can be swapped without a GPU")
    ap.add_argument("--raw-from", help="python: post-process saved raw scores instead of running the network")
    a = ap.parse_args()
    variants = a.variants.split(",") if a.variants else (["v0", "v3"] if a.bundle else ["v0"])
    if set(variants) - {"v0", "v3"}:
        raise SystemExit(f"unknown variant(s) {sorted(set(variants) - {'v0', 'v3'})}: v0, v3")
    if "v3" in variants and not a.bundle:
        raise SystemExit("v3 needs --bundle")
    if a.backend == "python" and not (a.ckpt or a.raw_from):
        raise SystemExit("python backend needs --ckpt")
    bundle = None
    bp = (os.path.join(a.bundle, "v3_bundle.json") if os.path.isdir(a.bundle) else a.bundle) if a.bundle else None
    if a.bundle and a.backend == "python":
        import v3ref
        bundle = v3ref.Bundle(bp)
    thr = thr_bins(a, bundle) if a.backend == "python" else None
    tag = a.model_tag or os.path.splitext(os.path.basename(a.ckpt or a.engine or "dgf"))[0].replace(".singlepass", "")
    a.key = a.key or f"dgf_{tag}"
    for label, seqs, sel, out_dir, dmeta in datasets(a):
        print(f"{label}: {len(sel)} sequences, {sum(len(seqs[i]) for i in sel) / 1e6:.1f} Mb, backend {a.backend}",
              flush=True)
        t0 = time.time()
        if a.backend == "python":
            calls, raw = call_python(a, seqs, sel, variants, bundle, thr)
        else:
            calls, raw = call_cpp(a, seqs, sel, variants), None
        os.makedirs(out_dir, exist_ok=True)
        meta = dict(model=tag, backend=a.backend, dataset=a.dataset, **dmeta, n_selected=len(sel),
                    ckpt=rel(a.ckpt) if a.ckpt else None, ckpt_md5=md5(a.ckpt) if a.ckpt else None,
                    engine=rel(a.engine) if a.engine else None, bundle=rel(a.bundle) if a.bundle else None,
                    thresholds=thr, raw_from=rel(a.raw_from) if a.raw_from else None,
                    date=datetime.datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t0, 1),
                    producer="code/dgf_partial/run_dgf.py")
        if a.backend == "cpp":
            meta.update(cpp_reranker=a.cpp_reranker, cpp_args=a.cpp_args)
        if bundle is not None:
            meta.update(bundle_params=bundle.params)
        if bp and "v3" in variants:
            meta.update(bundle_sha256=hashlib.sha256(open(bp, "rb").read()).hexdigest())
        for v, cl in calls.items():
            p = os.path.join(out_dir, f"{a.key}_{v}.npz")
            callsio.save_calls(p, cl, dict(meta, variant=v, key=f"{a.key}_{v}"))
            print(f"  -> {rel(p)}  {sum(len(c) for c in cl)} calls "
                  f"({sum(1 for c in cl for x in c if x[3] != 'c')} partial)", flush=True)
        if a.save_raw and raw is not None:
            p = os.path.join(out_dir, f"raw_{a.key}.npz")
            Cs = [raw[i][0] if i in raw else np.zeros((0, 4)) for i in range(len(seqs))]
            Ps = [raw[i][1] if i in raw else np.zeros((0, 4)) for i in range(len(seqs))]
            np.savez_compressed(p, **callsio.table4(Cs, "C"), **callsio.table4(Ps, "P"))
            print(f"  -> {rel(p)} (raw scores)", flush=True)


if __name__ == "__main__":
    main()
