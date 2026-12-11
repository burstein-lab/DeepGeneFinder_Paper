#!/usr/bin/env bash
# Download new candidate genomes into genomes/ (additive: existing genomes are skipped, nothing is removed).
# Usage: bash fetch_new.sh [manifest]  (default new_candidates.tsv: name in column 1, ftp_path in column 5);
# NAMES="a b c" restricts the names. Then reports genus match, CDS >= 100 and the translation tables.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
DST="$HERE/genomes"
MAN="${1:-$HERE/new_candidates.tsv}"
mkdir -p "$DST"
NAMES="${NAMES:-}"

dl_one() {
  local name="$1" ftp="$2"
  [ -s "$DST/$name.fasta" ] && [ -s "$DST/$name.gff" ] && { echo "  [$name] exists, skip"; return; }
  local base; base="$(basename "$ftp")"
  curl -sS -o "$DST/$name.fna.gz" "${ftp%/}/${base}_genomic.fna.gz" \
    && curl -sS -o "$DST/$name.gff.gz" "${ftp%/}/${base}_genomic.gff.gz" \
    && gunzip -f "$DST/$name.fna.gz" "$DST/$name.gff.gz" && mv -f "$DST/$name.fna" "$DST/$name.fasta"
  echo "  [$name] contigs=$(grep -c '^>' "$DST/$name.fasta" 2>/dev/null) CDS=$(grep -c $'\tCDS\t' "$DST/$name.gff" 2>/dev/null)"
}
export -f dl_one; export DST

# name<TAB>ftp rows, restricted to NAMES if set
rows="$(awk -F'\t' -v names="$NAMES" 'BEGIN{n=split(names,a," ");for(i=1;i<=n;i++)keep[a[i]]=1}
  !/^#/{if(names=="" || ($1 in keep)) print $1"\t"$5}' "$MAN")"
echo "=== downloading $(echo "$rows" | grep -c . ) genomes into $DST ==="
echo "$rows" | xargs -P 8 -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r n f <<< "{}"; dl_one "$n" "$f"'

echo "=== VERIFY (new names only) ==="
"${DGF_VENV:-python3}" - "$HERE" "$MAN" "$NAMES" <<'PY'
import sys, glob, os, re, collections
HERE, MAN, NAMES = sys.argv[1], sys.argv[2], sys.argv[3]
G=f"{HERE}/genomes"
want=set(NAMES.split()) if NAMES.strip() else None
rows=[l.rstrip("\n").split("\t") for l in open(MAN) if not l.startswith("#")]
names=[r[0] for r in rows] if want is None else [r[0] for r in rows if r[0] in want]
bad=[]; tabs=collections.Counter(); ok=0
for n in names:
    fa=f"{G}/{n}.fasta"; gff=f"{G}/{n}.gff"
    if not (os.path.exists(fa) and os.path.exists(gff)):
        bad.append((n,"missing file")); continue
    org=re.sub(r'^>\S+\s+','',open(fa).readline()).strip()
    hgen=re.findall(r'[A-Za-z]+', org.lstrip('[]')); hgen=hgen[0].lower() if hgen else "?"
    ngen=n.split("_")[0]
    if not (hgen.startswith(ngen[:5]) or ngen.startswith(hgen[:5])):
        bad.append((n, f"header genus '{hgen}' != '{ngen}' [{org[:40]}]"))
    cds=0; tset=collections.Counter()
    for line in open(gff):
        if "\tCDS\t" in line:
            cds+=1; m=re.search(r"transl_table=(\d+)",line); tset[m.group(1) if m else "NA"]+=1
    if cds<100: bad.append((n, f"CDS={cds}"))
    tabs[tset.most_common(1)[0][0] if tset else "NA"]+=1; ok+=1
print(f"checked {len(names)} new genomes; transl_table dist: {dict(tabs)}")
for n,why in bad: print(f"   BAD {n}: {why}")
print("VERIFY_OK" if not bad else f"VERIFY_ISSUES ({len(bad)})")
PY
