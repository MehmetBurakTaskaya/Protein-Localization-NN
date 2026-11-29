# Data dictionary

Every number below was counted from the downloaded files by `scripts/03_inspect_data.py`
(output: `results/dataset_report.json`). Sizes and SHA-256 sums of the files are in
`docs/data-manifest.json`.

## Files

| File | Source | Bytes | Used for |
|---|---|---:|---|
| `deeploc1/deeploc_data.fasta` | [DeepLoc 1.0, DTU Health Tech](https://services.healthtech.dtu.dk/services/DeepLoc-1.0/) | 7,650,134 | labels, sequences, official test flag |
| `light_attention/deeploc_complete_dataset.fasta` | [Stärk et al. 2021 repository](https://github.com/HannesStark/protein-localization), commit `7b0be1e` | 7,650,134 | byte-identical to the DTU file |
| `light_attention/deeploc_our_train_set.fasta` | same | 5,221,092 | training split |
| `light_attention/deeploc_our_val_set.fasta` | same | 935,779 | validation split |
| `light_attention/deeploc_test_set.fasta` | same | 1,594,743 | cross-check of the test set |
| `light_attention/setHARD.fasta` | same | 276,477 | second test set |
| `deeploc2/SortingSignalsSwissprot.csv` | [DeepLoc 2.0, DTU Health Tech](https://services.healthtech.dtu.dk/services/DeepLoc-2.0/) | 1,696,094 | annotated sorting-signal positions |

## DeepLoc 1.0 file

Header: `>ACCESSION Location-M|S|U [test]`. `M`, `S` and `U` mark membrane-bound, soluble and
unknown; the word `test` marks the held-out partition.

- **14,004 entries, not the 13,858 the paper reports.** The file carries an eleventh label,
  `Cytoplasm-Nucleus`, on 146 proteins. Without them the ten class counts equal Table 1 of the
  paper exactly. All 146 are on the training side (none flagged `test`) and all have membrane
  flag `U`. The paper states that proteins with more than one location were removed; these
  146 dual-location proteins are the exception the file keeps.
- **Test set: 2,773 proteins**, the same number the confusion matrix of the paper (Table 5)
  sums to. Training side: 11,231 entries, 11,085 without `Cytoplasm-Nucleus`.
- Accessions are unique. **50 groups of identical sequences** hold 105 entries (55 surplus
  copies): 45 groups lie entirely on the training side, 5 entirely in the test set, none span
  the two, and no group carries conflicting labels.
- Membrane flag: M 3,553, S 5,109, U 5,342.
- 34 sequences contain non-standard residues: X 76, U (selenocysteine) 30, Z 4, B 2. All
  five letters are tokens of the ESM-2 vocabulary.
- **Length**: mean 522, median 421, 5th-95th percentile 87-1,288, range 40-13,100.
  1,306 sequences (9.3%) exceed the 1,022 residues ESM-2 accepts; cutting them keeps 6.65 M
  of the 7.32 M residues.
- **Length differs by class**, so length alone carries signal: median 179 for
  Extracellular, 336 Mitochondrion, 373 Plastid, 406 Peroxisome, 408 ER, 460 Golgi,
  478 Lysosome/Vacuole, 482 Cytoplasm, 489 Nucleus, 530 Cell membrane.

| Class | All | Test |
|---|---:|---:|
| Nucleus | 4,043 | 808 |
| Cytoplasm | 2,542 | 508 |
| Extracellular | 1,973 | 393 |
| Mitochondrion | 1,510 | 302 |
| Cell membrane | 1,340 | 273 |
| Endoplasmic reticulum | 862 | 173 |
| Plastid | 757 | 152 |
| Golgi apparatus | 356 | 70 |
| Lysosome/Vacuole | 321 | 64 |
| Peroxisome | 154 | 30 |
| *Cytoplasm-Nucleus* | *146* | *0* |

## Homology partitioning

From the paper (Section 2.3.1): proteins were clustered with PSI-CD-HIT at 30% identity (or
E-value 10⁻⁶, alignment covering 80% of the shorter sequence) into 8,410 clusters, and whole
clusters were assigned to five folds; one fold is the test set. The file records only the
test flag, not the four training folds. Stärk et al. 2021 note that the test set was not
redundancy-reduced within itself.

## The light-attention split

Training 9,503, validation 1,678, test 2,768. Every entry is in the DTU file with the same
sequence and the same label; no validation or training protein is flagged `test`, and the
three files do not share accessions. Their paper text gives 1,158 validation proteins; the
file holds 1,678, the number also listed by Schmirler et al. 2024 (Table 2).

The 55 DTU entries absent from these files are exactly the 55 surplus copies of identical
sequences: one copy per group was kept. That accounts for the 5-protein difference between
the 2,773 and 2,768 test sets. The split keeps `Cytoplasm-Nucleus` (122 training, 23
validation). The authors state that validation shares at most 30% identity with training;
that was not re-checked here.

## setHARD

490 proteins, ten classes, all membrane flags `U`, built by Stärk et al. 2021 from a later
Swiss-Prot release with at most 20% identity to any DeepLoc protein. No accession and no
sequence is shared with the DeepLoc file. Its class mix differs from DeepLoc's: Cytoplasm 117,
Nucleus 99, Cell membrane 98, Extracellular 92, ER 34, Golgi 13, Lysosome/Vacuole 13,
Plastid 11, Mitochondrion 10, Peroxisome 3, so per-class values on it are unstable for the
small classes.

## DeepLoc 2.0 sorting signals

1,874 proteins with columns `ACC, AnnotEncoded, Kingdom, Sequence, Types`. `AnnotEncoded` is
one digit per residue (its length equals the sequence length in every row). The digit meanings
are not documented in the file; matching digits against the `Types` column gives 1 signal
peptide, 2 first transmembrane segment, 3 mitochondrial transit peptide, 4 chloroplast transit
peptide, 5 thylakoid transit peptide, 6 nuclear localization signal, 7 nuclear export signal,
8 peroxisomal targeting signal, 9 GPI anchor, 0 none. Signal counts: SP 1,011, TM 258, MT 242,
NLS 148, PTS 127, GPI 117, NES 100, CH 90, TH 42.

189 of these accessions are DeepLoc test proteins (186 with an identical sequence), 791 are
DeepLoc training proteins and 894 are not in DeepLoc.
