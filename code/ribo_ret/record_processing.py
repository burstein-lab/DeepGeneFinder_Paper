#!/usr/bin/env python
"""Record of the Ribo-RET read processing (reads -> P-site arrays), parsed from the run's own log and offset table.

riboret_process.py trimmed SRR8156056 with cutadapt, aligned with mappy and calibrated per-length 5'-end shifts (the
copy that made the arrays differs only in comments, paths, an unused option and its adapter candidate list). This
parses its stderr (data/ribo_ret/processing/ret.log) and offsets.tsv into processing.json (read by
make_numbers_article.py); tool versions are those of the current environment.

    python code/ribo_ret/record_processing.py
"""
import csv
import hashlib
import json
import os
import sys
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "..", "data", "ribo_ret", "processing")
VENV = os.path.dirname(os.environ.get("DGF_VENV", sys.executable))  # bin dir of the interpreter (code/paths.py)


def main():
    log = open(os.path.join(D, "ret.log")).read()
    ad = re.search(r"adapter: (\w+) \(in ([\d.]+)% of sampled reads\)", log)
    tot = re.search(r"total (\d+) reads, (\d+) mapped", log)
    cal = re.search(r"(\d+) annotated start codons for calibration", log)
    rows = list(csv.DictReader(open(os.path.join(D, "offsets.tsv")), delimiter="\t"))
    lens = [int(r["read_len"]) for r in rows]
    offs = [int(r["offset"]) for r in rows]
    kept = sum(int(r["reads"]) for r in rows)
    inputs = json.load(open(os.path.join(D, "..", "inputs.json")))
    if kept != inputs["ret_psites_total"]:  # the arrays build_truth.py read hold exactly these reads
        raise SystemExit(f"kept reads {kept} != inputs.json ret_psites_total {inputs['ret_psites_total']}")
    cut = subprocess.run([f"{VENV}/cutadapt", "--version"], capture_output=True, text=True).stdout.strip()
    mappy = subprocess.run([f"{VENV}/python", "-c", "import importlib.metadata as m; print(m.version('mappy'))"],
                           capture_output=True, text=True).stdout.strip()
    out = {
        "script": "code/ribo_ret/riboret_process.py",
        "script_sha256": hashlib.sha256(open(os.path.join(HERE, "riboret_process.py"), "rb").read()).hexdigest(),
        "reads": "SRR8156056 (RET_BWK), single-end 50 nt, from ENA",
        "adapter": ad.group(1), "adapter_pct_sampled": float(ad.group(2)),
        "cutadapt": {"version": cut, "options": "-a <adapter> -m 22 -M 45 (default error rate and overlap)"},
        "aligner": {"name": "mappy (minimap2 Python binding)", "version": mappy,
                    "options": "preset sr, k=14, w=2, best_n=1; first hit only, primary, MAPQ >= 3, main contig"},
        "no_filtering": "no rRNA, tRNA or duplicate removal",
        "trimmed_reads": int(tot.group(1)), "aligned_reads": int(tot.group(2)),
        "calibration_starts": int(cal.group(1)),
        "min_reads_per_length": 20000, "offset_search_nt": [4, 21],
        "kept_lengths_nt": [min(lens), max(lens)], "kept_reads": kept,
        "offsets_nt": [min(offs), max(offs)],
        "offsets": {r["read_len"]: int(r["offset"]) for r in rows},
    }
    json.dump(out, open(os.path.join(D, "processing.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "offsets"}, indent=1))


if __name__ == "__main__":
    main()
