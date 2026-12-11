#!/usr/bin/env python
"""Genus-disjoint held-out selection, several species per novel genus allowed, sorted by Swiss-Prot coverage.

Keeps the reference genomes of genera absent from the training and evaluation genomes with >= DGF_SP_FLOOR (default
20) reviewed Swiss-Prot proteins, at most DGF_N_CAP (default 140). Writes genomes_g100.tsv and genomes_g100.json.
"""
import collections, glob, os, re, json, csv as _csv
W = os.environ.get("DGF_WORK", os.path.join(os.environ.get("DGF_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "DeepGeneFinder")), "work"))   # training corpus (code/paths.py) (fallback only; genus list normally from manifests/)
HERE=os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("DGF_G100_REF", os.path.normpath(os.path.join(HERE, "..", "..", "data", "heldout_g100", "ref")))
ASM=os.path.join(REF,"asm_refrep.tsv")   # NCBI assembly summary rows (reference / representative)
OX=os.path.join(REF,"all_ox.txt")        # UniProt reviewed entries: one OX taxid per line
MANIFESTS=os.path.normpath(os.path.join(HERE,"..","..","manifests"))
FLOOR=int(os.environ.get("DGF_SP_FLOOR","20")); NCAP=int(os.environ.get("DGF_N_CAP","140"))
WEIRD={"sodalis","buchnera","wigglesworthia","blochmannia","carsonella","sulcia","hodgkinia",
       "tremblaya","nasuia","zinderia","portiera","baumannia","riesia"}
DROP={"gillisella_vitis"}
def gs(n):
    t=re.findall(r"[a-z0-9]+",n.lower()); return (t[0],t[1]) if len(t)>1 else ((t[0] if t else ""),"")
def sanitize(org):
    toks=re.findall(r"[a-z0-9]+",org.lower()); drop={"subsp","str","serovar","pv","substr","sp"}
    return "_".join([t for t in toks if t not in drop][:4])
counts=collections.Counter()
for line in open(OX):
    t=line.strip()
    if t: counts[t]+=1
def _training_genera():
    """Training genera: manifests/training_genera.csv, else derived from the $DGF_WORK train/eval corpus."""
    csvp=os.path.join(MANIFESTS,"training_genera.csv")
    if os.path.exists(csvp):
        return {r[0] for i,r in enumerate(_csv.reader(open(csvp))) if i and r}
    union=set()
    for d in ["ncbi_train_v3","ncbi_train_v5","ncbi_train","ncbi_eval_v3","ncbi_eval_v5","ncbi_eval"]:
        union|={os.path.basename(f)[:-6] for f in glob.glob(f"{W}/{d}/*.fasta")}
    return {gs(n)[0] for n in union}
excl=_training_genera()
rows=[]
for line in open(ASM):
    p=line.rstrip("\n").split("\t")
    if len(p)<8 or p[7]!="bacteria": continue
    acc,refcat,taxid,sptx,org,level,ftp,grp=p
    g,s=gs(org)
    if not s or g in WEIRD or g in excl or ftp in ("","na"): continue
    sp=counts.get(taxid,0)+(counts.get(sptx,0) if sptx!=taxid else 0)
    rows.append(dict(acc=acc,refcat=refcat,taxid=taxid,sptx=sptx,org=org,level=level,ftp=ftp,sp=sp))
def qual(r): return (0 if r["level"]=="Complete Genome" else (1 if r["level"]=="Chromosome" else 2),
                     0 if r["refcat"]=="reference genome" else 1)
rows.sort(key=lambda r:(-r["sp"],qual(r)))
picks,seen=[],collections.Counter()
for r in rows:
    if r["sp"]<FLOOR: break
    nm=sanitize(r["org"])
    if nm in DROP: continue
    if seen[nm]: nm=f"{nm}_{r['acc'].split('_')[1].split('.')[0]}"
    seen[nm]+=1
    picks.append(dict(name=nm,accession=r["acc"],taxid=r["taxid"],species_taxid=r["sptx"],
                      ftp_path=r["ftp"],sp_reviewed=r["sp"],organism=r["org"]))
    if len(picks)>=NCAP: break
with open(f"{HERE}/genomes_g100.tsv","w") as fh:
    fh.write("#name\taccession\ttaxid\tspecies_taxid\tftp_path\tsp_reviewed\torganism\n")
    for p in picks:
        fh.write(f"{p['name']}\t{p['accession']}\t{p['taxid']}\t{p['species_taxid']}\t{p['ftp_path']}\t{p['sp_reviewed']}\t{p['organism']}\n")
json.dump(picks,open(f"{HERE}/genomes_g100.json","w"),indent=2)
ng=len({gs(p['organism'])[0] for p in picks})
print(f"selected {len(picks)} genus-disjoint genomes across {ng} novel genera (FLOOR sp>={FLOOR}, multi/genus)")
print(f"  sp>=300:{sum(1 for p in picks if p['sp_reviewed']>=300)} sp>=100:{sum(1 for p in picks if p['sp_reviewed']>=100)} sp>=50:{sum(1 for p in picks if p['sp_reviewed']>=50)} min:{min(p['sp_reviewed'] for p in picks)}")
