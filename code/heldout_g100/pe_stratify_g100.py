#!/usr/bin/env python
"""SwissProt PE-level (evidence tier) stratification for the 100-genome genus-disjoint panel.

Maps each verified start to its SwissProt protein (tblastn best hit, both sp_cache dirs), takes its PE level from the
reviewed-FASTA header, and re-scores every caller on PE=1 / PE<=2 / all-mapped / full.
Env: DGF_OUTDIR (reads preds_cache/ and sp_panel_g100.json; writes pe_stratification_g100.json), DGF_SPGFF.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

OUT = os.environ["DGF_OUTDIR"]
SPGFF = os.environ["DGF_SPGFF"]
HG = os.path.dirname(os.path.abspath(__file__))
PREDS = os.path.join(OUT, "preds_cache")
DATA = os.environ.get("DGF_DATA_G100",
                     os.path.join(HG, "..", "..", "data", "heldout_g100"))
CACHES = [os.path.join(DATA, "sp_cache"), os.path.join(DATA, "sp_cache_new")]
TOOLS = {"DGF cl1": "DGF_cl1", "GeneMarkS2": "GeneMarkS2", "Prodigal single": "Prodigal_single",
         "Prodigal meta": "Prodigal_meta", "MetaGeneMark2": "MetaGeneMark2", "GeneLM": "GeneLM",
         "FragGeneScan": "FragGeneScan", "Glimmer3": "Glimmer3", "Balrog": "Balrog"}
# extra tools (e.g. the DGF speed variants): PE_EXTRA_TOOLS="label=cache_dir,label=cache_dir"
for _spec in filter(None, os.environ.get("PE_EXTRA_TOOLS", "").split(",")):
    _lbl, _dir = _spec.split("=", 1)
    TOOLS[_lbl.strip()] = _dir.strip()
OUTNAME = os.environ.get("PE_OUTNAME", "pe_stratification_g100.json")


def cache_file(sub, name):
    for c in CACHES:
        p = os.path.join(c, sub, name)
        if os.path.exists(p):
            return p
    return None


def parse_gff(path):
    out = set()
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        c = ln.rstrip("\n").split("\t")
        if len(c) < 8 or c[2] != "CDS":
            continue
        out.add((int(c[3]) - 1, int(c[4]), -1 if c[6] == "-" else 1))
    return out


def parse_preds(path):
    out = set()
    if not path or not os.path.exists(path):
        return out
    for ln in open(path):
        if not ln.strip():
            continue
        p = ln.rstrip("\n").split("\t")
        out.add((int(p[0]), int(p[1]), int(p[2])))
    return out


def score(pred_set, verified_subset):
    pred_stops = {(b if st == 1 else a, st) for (a, b, st) in pred_set}
    det = exa = 0
    for (a, b, st) in verified_subset:
        if (b if st == 1 else a, st) in pred_stops:
            det += 1
        if (a, b, st) in pred_set:
            exa += 1
    return det, exa, len(verified_subset)


def parse_tblastn_map(path):
    if not path or not os.path.exists(path):
        return {}
    best = {}
    for ln in open(path):
        if not ln.strip():
            continue
        c = ln.rstrip("\n").split("\t")
        if len(c) < 15 or not (float(c[2]) >= 98.0 and int(c[6]) == 1 and int(c[7]) == int(c[12])):
            continue
        sstart, send, bits, sframe = int(c[8]), int(c[9]), float(c[11]), int(c[14])
        orf = (sstart - 1, send + 3, 1) if sframe > 0 else (send - 4, sstart, -1)
        if c[0] not in best or bits > best[c[0]][0]:
            best[c[0]] = (bits, orf)
    orf2accs = defaultdict(set)
    for q, (_, orf) in best.items():
        orf2accs[orf].add(q.split("|")[1] if "|" in q else q)
    return orf2accs


def parse_pe(path):
    acc2pe = {}
    if not path or not os.path.exists(path):
        return acc2pe
    for ln in open(path):
        if not ln.startswith(">"):
            continue
        h = ln[1:].rstrip("\n")
        acc = h.split()[0].split("|")[1] if "|" in h.split()[0] else h.split()[0]
        for tok in h.split():
            if tok.startswith("PE="):
                acc2pe[acc] = int(tok[3:]); break
    return acc2pe


def main():
    sm = json.load(open(os.path.join(OUT, "sp_panel_g100.json")))
    panel = sm["start_metrics"]
    genomes = sm["panel_genomes"]
    print(f"[genus-100] {len(genomes)} genomes; PE tiers for {list(TOOLS)}", flush=True)

    verified = {g: parse_gff(os.path.join(SPGFF, g + ".gff")) for g in genomes}
    preds = {t: {g: parse_preds(os.path.join(PREDS, d, g + ".tsv")) for g in genomes} for t, d in TOOLS.items()}

    # validation anchor: computed full triples vs sp_panel_g100 per_genome
    full = {}
    mm = 0
    for t in TOOLS:
        full[t] = {}
        ref = panel.get(t, {}).get("per_genome", {})  # extra variants have no anchor entry
        for g in genomes:
            trip = score(preds[t][g], verified[g])
            full[t][g] = trip
            if g in ref and list(trip) != list(ref[g]):
                mm += 1
    print(f"validation: {'PASS' if mm == 0 else f'{mm} per-genome mismatches (non-fatal)'}", flush=True)

    # PE per verified start (min PE over mapped accessions)
    evidence, mapped, unmapped, pe_dist = {}, 0, 0, defaultdict(int)
    for g in genomes:
        orf2accs = parse_tblastn_map(cache_file("sp_tblastn", g + ".tsv"))
        acc2pe = parse_pe(cache_file("sp_faa", g + ".faa"))
        ev = {}
        for v in verified[g]:
            accs = orf2accs.get(v)
            pes = [acc2pe[a] for a in accs if a in acc2pe] if accs else []
            if pes:
                ev[v] = min(pes)
            else:
                unmapped += 1
        evidence[g] = ev
        mapped += len(ev)
        for pe in ev.values():
            pe_dist[pe] += 1
    total = mapped + unmapped
    print(f"coverage: {mapped}/{total} = {100*mapped/total:.2f}% mapped; PE dist {dict(sorted(pe_dist.items()))}", flush=True)

    def subset_for(g, kind):
        ev = evidence[g]
        if kind == "full":
            return verified[g]
        if kind == "all-mapped":
            return set(ev)
        if kind == "PE=1":
            return {v for v, pe in ev.items() if pe == 1}
        if kind == "PE<=2":
            return {v for v, pe in ev.items() if pe <= 2}

    results = {}
    for t in TOOLS:
        results[t] = {}
        for kind in ["full", "all-mapped", "PE=1", "PE<=2"]:
            td = te = tn = 0
            per_genome = {}
            for g in genomes:
                d, e, n = full[t][g] if kind == "full" else score(preds[t][g], subset_for(g, kind))
                td += d; te += e; tn += n
                per_genome[g] = [d, e, n]  # detected, exact, n_verified -> micro-F1 bootstrap
            P = te / td if td else 0.0
            R = te / tn if tn else 0.0
            results[t][kind] = {"n": tn, "detected": td, "exact": te,
                                "start_P": round(P, 6), "start_R": round(R, 6),
                                "start_F1": round(2 * P * R / (P + R) if (P + R) else 0.0, 6),
                                "per_genome": per_genome}

    n_pe1_genomes = sum(1 for g in genomes if any(pe == 1 for pe in evidence[g].values()))
    out = {"panel": "genus-100", "n_genomes": len(genomes),
           "coverage": {"n_verified_total": total, "mapped": mapped, "unmapped": unmapped,
                        "pct_mapped": round(100 * mapped / total, 3)},
           "pe_distribution": dict(sorted(pe_dist.items())),
           "subset_counts": {"PE=1": sum(1 for g in genomes for pe in evidence[g].values() if pe == 1),
                             "PE<=2": sum(1 for g in genomes for pe in evidence[g].values() if pe <= 2),
                             "all-mapped": mapped},
           "n_pe1_genomes": n_pe1_genomes, "results": results}
    json.dump(out, open(os.path.join(OUT, OUTNAME), "w"), indent=2)

    print("\n=== PE-stratified start-F1 (genus-100) ===")
    for t in TOOLS:
        r = results[t]
        print(f"  {t:16s} full {r['full']['start_F1']:.4f}  all-mapped {r['all-mapped']['start_F1']:.4f}  "
              f"PE<=2 {r['PE<=2']['start_F1']:.4f}  PE=1 {r['PE=1']['start_F1']:.4f} (n_PE1={r['PE=1']['n']})")
    print(f"\nsaved -> {OUT}/{OUTNAME}")


if __name__ == "__main__":
    main()
