# DeepGeneFinder - paper reproduction

This repository reproduces the paper *DeepGeneFinder: a fast, accurate gene caller for prokaryotes and
metagenomes*. It holds the manuscript sources and built PDFs (main text with Methods and Extended Data,
Supplementary Information, display items), the code that regenerates every number, table, figure and Source Data
file in them from recorded results, the result JSONs and cached gene-caller predictions, and the genome manifests.

```
paper/      the three documents, their generated inputs, figures and Source Data
code/       the build stages and every measurement producer
data/       result JSONs and cached calls (tracked); the Zenodo data archive unpacks here
manifests/  genome accessions and panel definitions
```

**Start with [REPRODUCE.md](REPRODUCE.md):** setup, `bash build.sh` (CPU only, no network) and how each measurement
was produced.

**Data.** Genomes, reference annotations and caller predictions that git does not track, and the model checkpoints,
are in one Zenodo record: https://doi.org/10.5281/zenodo.25100477. [DATA.md](DATA.md) lists what each archive
holds, where to unpack it and what is not distributed.

**Code.** The DeepGeneFinder gene caller (Python package, C++/TensorRT engine and the released model) is in the
companion code repository, https://github.com/burstein-lab/DeepGeneFinder (release tag v0.2.4).

**Citation.** Zorea, A. & Burstein, D. DeepGeneFinder: a fast, accurate gene caller for prokaryotes and
metagenomes. bioRxiv (2026), https://doi.org/10.64898/2026.12.12.773494. Data and model files: Zorea, A. &
Burstein, D. DeepGeneFinder 0.2.4: data and model files. Zenodo, https://doi.org/10.5281/zenodo.25100477 (2026).

**License.** Copyright (C) 2024-2026 Asaf Zorea and David Burstein. The code (`code/`, `build.sh`, `verify_build.sh`) is
licensed under the GNU General Public License v3.0 or later ([LICENSE](LICENSE)). The manuscript text, figures, tables,
Source Data, result data and manifests (`paper/`, `data/`, `manifests/` and the Zenodo data archive) are licensed under
the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0).
Third-party material in them keeps its providers' terms: genome sequences and annotations from NCBI,
UniProtKB/Swiss-Prot entries (CC BY 4.0), and results derived from the CAMI II benchmark and the Ribo-RET sequencing
data ([DATA.md](DATA.md) lists the sources). The model checkpoints are licensed separately under CC BY-NC 4.0 (the
models archive's `models/LICENSE.md`).