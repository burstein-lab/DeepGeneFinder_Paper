#!/usr/bin/env bash
# Fetch the CAMI II marine raw data into data/cami/raw/ (git-ignored) and check every md5.
#
#   bash code/cami/fetch_cami.sh                     # download (~1.8 GB) from the official sources
#   bash code/cami/fetch_cami.sh --from-dir DIR      # copy from a local mirror holding the same three files
#   bash code/cami/fetch_cami.sh --genomes           # also unpack the 977 source genomes (3.6 GB; for gt_*.py)
#
# Sources (CAMI II marine; md5s as recorded at the study's download):
#   GSA + mapping, sample 0  https://frl.publisso.de/data/frl:6425521/marine/short_read/marmgCAMI2_sample_0_contigs.tar.gz
#   source genomes           https://frl.publisso.de/data/frl:6425521/marine/marmgCAMI2_genomes.tar.gz
#   pooled MEGAHIT (>= 1 kb) https://zenodo.org/api/records/10437337/files/CAMI2_MEGAHIT.zip/content  (10.5281/zenodo.10437337)
set -eu
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$HERE/data/cami/raw"
mkdir -p "$RAW"; cd "$RAW"
FROM=""; GENOMES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from-dir) FROM="$2"; shift 2;;
    --genomes) GENOMES=1; shift;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
B=https://frl.publisso.de/data/frl:6425521
FILES=(
  "marmgCAMI2_sample_0_contigs.tar.gz|412b657ec10dda4d6510aaf39f0236f8|$B/marine/short_read/marmgCAMI2_sample_0_contigs.tar.gz"
  "marmgCAMI2_genomes.tar.gz|6a13f73fbab42b6037efb1df5ae6d1c8|$B/marine/marmgCAMI2_genomes.tar.gz"
  "CAMI2_MEGAHIT.zip|291cfe72e1fdd5e8c42e0ed0a6682008|https://zenodo.org/api/records/10437337/files/CAMI2_MEGAHIT.zip/content"
)
for e in "${FILES[@]}"; do
  IFS='|' read -r f m url <<<"$e"
  if [ -f "$f" ] && [ "$(md5sum "$f" | cut -d' ' -f1)" = "$m" ]; then echo "ok (cached)  $f"; continue; fi
  if [ -n "$FROM" ]; then cp "$FROM/$f" "$f.part"; else curl -L --fail --retry 5 -o "$f.part" "$url"; fi
  got=$(md5sum "$f.part" | cut -d' ' -f1)
  [ "$got" = "$m" ] || { echo "MD5 MISMATCH $f: $got != $m" >&2; exit 1; }
  mv "$f.part" "$f"; echo "ok (md5)     $f"
done
# unpack what the stage needs: the GSA contigs + mapping, and the MEGAHIT Marine assembly
[ -f simulation_short_read/2018.08.15_09.49.32_sample_0/contigs/anonymous_gsa.fasta.gz ] || \
  tar xzf marmgCAMI2_sample_0_contigs.tar.gz
[ -f CAMI2_MEGAHIT/Marine_MA/marmgCAMI2_short_read_pooled_megahit_assembly_f1k_clean.fasta ] || \
  unzip -q -o CAMI2_MEGAHIT.zip 'CAMI2_MEGAHIT/Marine_MA/*.fasta'
if [ "$GENOMES" = 1 ] && [ ! -d simulation_short_read/genomes ]; then tar xzf marmgCAMI2_genomes.tar.gz; fi
echo "raw CAMI data ready in $RAW"
