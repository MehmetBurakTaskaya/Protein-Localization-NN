# Version 2 data dictionary

Every number below was counted by `scripts/v2/02_build_hpa.py` (`results/v2/hpa_summary.json`) and
`scripts/v2/03_homology.py` (`results/v2/hpa_homology.json`). Sizes and SHA-256 sums of the downloads
are in `docs/v2-data-manifest.json`.

## Files

| File | Source | Bytes | Used for |
|---|---|---:|---|
| `deeploc2_hpa/hpa_testset.csv` | [DeepLoc 2.0, DTU Health Tech](https://services.healthtech.dtu.dk/services/DeepLoc-2.0/) | 570,089 | the untouched test set of version 2 |
| `mmseqs2/mmseqs-win64.zip` | [MMseqs2 release 20-ae60e](https://github.com/soedinglab/MMseqs2/releases/tag/20-ae60e) | 26,225,571 | homology search |
| ESM-2 650M, `model.safetensors` | Hugging Face `esm2_t33_650M_UR50D`, revision `08e4846` | 2,609,506,392 | embeddings |

## The HPA test set

Columns: `sid` (Ensembl protein id), one 0/1 column for each of eight locations (Cell membrane,
Cytoplasm, Endoplasmic reticulum, Golgi apparatus, Lysosome/Vacuole, Mitochondrion, Nucleus,
Peroxisome), `Lengths` and `fasta` (the sequence). There is no Extracellular and no Plastid column:
the set comes from immunofluorescence microscopy of human cells. DeepLoc 2.0 kept only the
*Enhanced* and *Supported* reliability levels.

- **1,717 human proteins**: 1,367 with one location, 307 with two, 43 with three.
- With one location: Nucleus 664, Cytoplasm 263, Mitochondrion 175, Cell membrane 161, Golgi 64,
  ER 31, Peroxisome 7, Lysosome/Vacuole 2.
- Any location: Nucleus 893, Cytoplasm 562, Cell membrane 287, Mitochondrion 196, Golgi 86, ER 77,
  Peroxisome 7, Lysosome/Vacuole 2. These match the counts in Table 2 of the DeepLoc 2.0 paper.
- Median length 170 residues; 67 sequences exceed 1,022 residues. No identical sequences within
  the set. The `Lengths` column equals the sequence length for every protein.

## Homology to the training data

DeepLoc 2.0 ensured that no HPA protein shares more than 30 % global identity with *its own*
training set. That guarantee does not extend to the DeepLoc 1.0 data used here: 4 HPA sequences are
identical to DeepLoc 1.0 proteins. The search below therefore removes HPA proteins homologous to the
11,036 training and validation proteins.

- MMseqs2 `easy-search`, sensitivity 7.5, E-value cut 10, at most 2,000 targets per query.
- Removal rule (DeepLoc's own partitioning criterion): any alignment that covers at least 80 % of the
  shorter sequence and has at least 30 % identity or an E-value of at most 1e-6.
- 1,374 HPA proteins had at least one hit; **244 were removed** (185 by identity, 105 by E-value;
  some by both), **1,473 kept**. Among the kept proteins, the highest identity of any alignment
  covering 80 % of the shorter sequence is 29.4 %.
- Kept: 1,158 with one location, 277 with two, 38 with three. Any location: Nucleus 785, Cytoplasm
  477, Cell membrane 256, Mitochondrion 165, Golgi 73, ER 65, Peroxisome 3, Lysosome/Vacuole 2.

The kept ids are listed in `results/v2/hpa_clean_ids.txt`.
