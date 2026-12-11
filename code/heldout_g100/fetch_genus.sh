#!/usr/bin/env bash
# Download the genus-disjoint candidate pool of genomes_g100.tsv (select_genus_multi.py) to genomes_genus/, then
# check every file (header genus matches the name, >= 100 CDS, no duplicates, translation tables); reports only.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
DST="$HERE/genomes_genus"
MAN="$HERE/genomes_g100.tsv"
rm -rf "$DST"; mkdir -p "$DST"

dl_one() {
  local name="$1" ftp="$2"
  local base; base="$(basename "$ftp")"
  curl -sS -o "$DST/$name.fna.gz" "${ftp%/}/${base}_genomic.fna.gz" \
    && curl -sS -o "$DST/$name.gff.gz" "${ftp%/}/${base}_genomic.gff.gz" \
    && gunzip -f "$DST/$name.fna.gz" "$DST/$name.gff.gz" && mv -f "$DST/$name.fna" "$DST/$name.fasta"
  echo "  [$name] contigs=$(grep -c '^>' "$DST/$name.fasta" 2>/dev/null) CDS=$(grep -c $'\tCDS\t' "$DST/$name.gff" 2>/dev/null)"
}
export -f dl_one; export DST
echo "=== downloading $(tail -n +2 "$MAN" | wc -l) genomes ==="
tail -n +2 "$MAN" | awk -F'\t' '{print $1"\t"$5}' \
  | xargs -P 8 -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r n f <<< "{}"; dl_one "$n" "$f"'

echo "=== VERIFY ==="
"${DGF_VENV:-python3}" - "$HERE" <<'PY'
import sys, glob, os, re, hashlib, collections
HERE=sys.argv[1]; G=f"{HERE}/genomes_genus"
man={l.split("\t")[0]: l.rstrip("\n").split("\t") for l in open(f"{HERE}/genomes_g100.tsv") if not l.startswith("#")}
bad=[]; md5=collections.defaultdict(list); tabs=collections.Counter()
for fa in sorted(glob.glob(f"{G}/*.fasta")):
    n=os.path.basename(fa)[:-6]; gff=fa[:-6]+".gff"
    hdr=open(fa).readline()
    org=re.sub(r'^>\S+\s+','',hdr).strip()
    hgen=re.findall(r'[A-Za-z]+', org.lstrip('[]'))
    hgen=hgen[0].lower() if hgen else "?"
    ngen=n.split("_")[0]
    if not (hgen.startswith(ngen[:5]) or ngen.startswith(hgen[:5])):
        bad.append((n, f"header genus '{hgen}' != name '{ngen}'  [{org[:40]}]"))
    h=hashlib.md5(open(fa,'rb').read()).hexdigest(); md5[h].append(n)
    cds=0; tset=collections.Counter()
    for line in open(gff):
        if "\tCDS\t" in line:
            cds+=1; m=re.search(r"transl_table=(\d+)",line); tset[m.group(1) if m else "NA"]+=1
    if cds<100: bad.append((n, f"CDS={cds}"))
    tabs[tset.most_common(1)[0][0] if tset else "NA"]+=1
dups=[v for v in md5.values() if len(v)>1]
print(f"genomes: {len(glob.glob(f'{G}/*.fasta'))}")
print(f"transl_table dist: {dict(tabs)}")
print(f"content duplicates: {dups if dups else 'none'}")
print(f"name<->content mismatches / bad: {len(bad)}")
for n,why in bad[:20]: print(f"   {n}: {why}")
print("VERIFY_OK" if not bad and not dups else "VERIFY_FAILED")
PY
