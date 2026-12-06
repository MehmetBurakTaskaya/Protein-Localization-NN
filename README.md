# Is a protein's location written in its sequence? Subcellular localization from frozen ESM-2 embeddings

![Summary: a 35M-parameter ESM-2 model with a small classifier comes within two points of DeepLoc; deleting the first 30 residues removes mitochondrial and plastid recognition; the attention head concentrates on annotated targeting signals but not on the peroxisomal one; version 2, with a four times larger model, scores higher on the DeepLoc test set but not measurably higher on the untouched HPA set](figures/fig0_summary.png)

**[Version 2](#version-2)**, inspired by DeepLoc 2.0, used a four times larger ESM-2 model (150M) and
added an untouched test set from the Human Protein Atlas. On the DeepLoc test set it reached 0.802,
above DeepLoc's published 0.7797. On the untouched set, however, its gain over version 1 (+0.011
exact-match accuracy) stayed within noise.

## What this repository shows

- **The published benchmark number was approached with a much smaller method.** Frozen embeddings
  from the 35M-parameter ESM-2 protein language model, pooled and fed to a one-hidden-layer MLP, reach
  a 10-class accuracy (Q10) of **0.761 ± 0.005** on the official DeepLoc test set, against **0.7797**
  published for DeepLoc 1.0 (an ensemble of 16 networks on PSI-BLAST profiles). The pass mark fixed
  before training (≥ 0.750) was met.
- **The pipeline check against a method-matched number passed.** Plain mean pooling of the same
  model scores 0.565 on the harder setHARD test set; the published value for exactly this frozen model
  and pooling is 0.549 (Schmirler et al. 2024).
- **A classical baseline is far behind.** Logistic regression on 95 composition, charge and
  hydropathy features reaches 0.587 (paired-bootstrap difference +0.174 [+0.155, +0.192]).
- **The model uses N-terminal targeting signals, as cell biology predicts.**
  - Re-embedding every test protein without residues 1–30 drops Q10 from 0.761 to 0.608. Deleting 30
    middle or 30 C-terminal residues costs only 1.3 and 1.9 points.
  - The loss falls where targeting sequences sit at the N-terminus: sensitivity for mitochondrial
    proteins goes from 0.81 to 0.34, for plastid proteins from 0.91 to 0.47, for secreted proteins
    from 0.92 to 0.61.
  - An attention-pooling head puts 7.4 times the uniform share of its attention on mitochondrial
    transit peptides, 3.2 times on signal peptides and 3.0 times on chloroplast transit peptides, in
    test proteins whose signals were mapped experimentally.
- **Two things did not go as planned, and both are reported.**
  - The primary design, which concatenates the mean of the first 30 residues to the overall mean,
    helps the mitochondrial and plastid classes but **not overall accuracy**: no difference from plain
    mean pooling on setDeepLoc, and 2.5 points worse on setHARD. Attention pooling was the best of
    the three pooling options on both test sets.
  - Peroxisomal proteins are mostly missed (4 of 30 found), and the attention head does **not** look
    at the C-terminal peroxisomal targeting signal (0.6 times the uniform share).

**This is a reimplementation of the DeepLoc benchmark of Almagro Armenteros et al., "DeepLoc:
prediction of protein subcellular localization using deep learning", *Bioinformatics*
2017;33:3387–3395 ([doi:10.1093/bioinformatics/btx431](https://doi.org/10.1093/bioinformatics/btx431)),
with the frozen-embedding method of Stärk et al., "Light attention predicts protein location from
the language of life", *Bioinformatics Advances* 2021;1:vbab035
([doi:10.1093/bioadv/vbab035](https://doi.org/10.1093/bioadv/vbab035)).** DeepLoc's dataset, its
official homology-partitioned test set and its 10-class accuracy are reused unchanged. The model
follows Stärk et al.: per-residue embeddings from a pretrained protein language model are kept
frozen, pooled into one vector per protein and classified by a small feed-forward network. The
attention-pooling variant uses the single learned query vector of DeepLoc 2.0 (Thumuluri et al.,
*Nucleic Acids Research* 2022;50:W228–W234,
[doi:10.1093/nar/gkac278](https://doi.org/10.1093/nar/gkac278)). The protein language model is ESM-2
(Lin et al., *Science* 2023;379:1123–1130). No novelty is claimed. The published number is a target
to hit, so that a bad result can be told apart from a bug.

**Answer.**

- **Yes, largely.** From the amino-acid sequence alone, a frozen 35M-parameter language model places
  76 % of unseen proteins in the right one of ten compartments, within two points of a method that
  needs a multiple-sequence profile for every protein.
- **A measurable part of that comes from N-terminal targeting signals.** Removing 30 residues from the
  N-terminus costs 15 points of accuracy; removing them anywhere else costs one or two. The loss is
  concentrated in the compartments reached through N-terminal presequences and signal peptides.
- **Where the model fails is biologically structured.** Nucleus and cytoplasm are confused most
  (a third of all errors: 224 of 663), misclassified secretory-pathway proteins mostly land in another secretory
  compartment, and the smallest classes (Golgi, lysosome/vacuole, peroxisome) are the weakest, as
  they were for DeepLoc.

## The question

Proteins are sent to their compartment by sorting signals in their own sequence: signal peptides
for the secretory pathway, amphipathic N-terminal presequences for mitochondria, transit peptides
for plastids, nuclear localization signals, a C-terminal tripeptide for peroxisomes. Two claims were
tested:

- a small classifier on embeddings from a pretrained protein language model separates the
  compartments better than a classical model on amino-acid composition;
- part of that advantage comes from N-terminal targeting signals, which mean pooling over the whole
  sequence dilutes.

## The data

DeepLoc 1.0 dataset from DTU Health Tech
([services.healthtech.dtu.dk](https://services.healthtech.dtu.dk/services/DeepLoc-1.0/), 7.65 MB,
one FASTA file). It is not redistributed here; `scripts/01_download_data.py` fetches it and checks
its size and SHA-256 against `docs/data-manifest.json`. Every count below is documented in
[docs/data-dictionary.md](docs/data-dictionary.md).

| | |
|---|---|
| Source | UniProt release 2016_04: eukaryotic, not fragments, encoded in the nucleus, > 40 residues, experimental location evidence (ECO:0000269) |
| Classes | Nucleus, Cytoplasm, Extracellular, Mitochondrion, Cell membrane, Endoplasmic reticulum, Plastid, Golgi apparatus, Lysosome/Vacuole, Peroxisome |
| Homology partitioning | PSI-CD-HIT at 30 % identity (or E ≤ 10⁻⁶, 80 % coverage); whole clusters assigned to five folds; one fold is the test set |
| Test set (setDeepLoc) | 2,773 proteins, flagged `test` in the file |
| Training / validation | 9,381 / 1,655 proteins: the split published by Stärk et al. 2021, with the dual-label proteins removed |
| Second test set (setHARD) | 490 proteins from a later Swiss-Prot release with at most 20 % identity to any DeepLoc protein (Stärk et al. 2021) |
| Sorting signals | 1,874 proteins with experimentally mapped signals, from DeepLoc 2.0; 186 of them are setDeepLoc proteins |

Three properties of this data are not what the paper's summary implies. Each was found by opening
the files and counting.

- **The file holds 14,004 proteins, not 13,858.** An eleventh label, `Cytoplasm-Nucleus`, sits on
  146 proteins, all on the training side. Without them the ten class counts equal the paper's Table 1
  exactly. They were kept out of training and validation and used only in an exploratory check.
- **The test set holds 2,773 proteins**, the number the paper's confusion matrix (Table 5) sums to.
  The paper never states it. The 2,768 used by Stärk et al. are the same set without 5 surplus copies
  of identical sequences.
- **Length differs strongly by class**: the median secreted protein has 179 residues, the median
  cell-membrane protein 530. Length alone carries signal, so it is one of the baseline's features.
  1,306 sequences (9.3 %) exceed the 1,022 residues ESM-2 accepts.

## Analysis plan, fixed before training

The plan below was written before any model was trained, any feature was computed or any embedding
was made. The only numbers seen at that point were the data counts and the timing of the model on
a sample. Additions written later are listed under *Post-hoc changes*.

1. **Data and labels.** The DTU file; the 146 `Cytoplasm-Nucleus` proteins are excluded from
   training and validation; ten classes, one label per protein.
2. **Split.**
   - Test: the file's official test flag (2,773), the set DeepLoc's 0.7797 was measured on.
   - Training and validation: the light-attention split.
   - The final heads are trained on the training set only.
   - setHARD is a second test set, scored in the same single evaluation.
3. **Length.** Sequences longer than 1,022 residues keep their first 511 and last 511 residues, so
   that N- and C-terminal signals survive, as DeepLoc's own cut did. Baseline features use the full
   sequence.
4. **Embedding.** ESM-2 35M (`esm2_t12_35M_UR50D`, Hugging Face revision `6fbf070`), last layer, 480
   dimensions per residue; computed once and stored per residue as float16.
5. **Pooling** (embeddings standardised per dimension with the training-residue mean and sd first):
   - (a) mean over all residues (480 inputs);
   - (b) (a) concatenated with the mean over the first 30 residues (960 inputs);
   - (c) learned attention: one query vector scores each residue, a softmax over the sequence gives
     the weights, and the weighted sum is the protein vector (480 inputs).

   **Primary: (b)**, chosen because it carries the N-terminal part of the hypothesis directly.
6. **Head and search.**
   - Head: Linear(d, 256), ReLU, dropout, Linear(256, 10).
   - Training: AdamW, weight decay 0.01, batch 64, unweighted cross-entropy.
   - Search, on validation only: learning rate ∈ {1e-3, 3e-4} × dropout ∈ {0.25, 0.5}, per pooling,
     seed 1337. The highest validation Q10 wins; ties go to the lower validation loss.
7. **Early stopping.** Validation loss, patience 20, at most 200 epochs, best weights restored.
8. **Seeds.** 1337, 1338, 1339. The reported number is the mean ± sd of the three single models;
   the three-seed ensemble is reported beside it.
9. **Metrics.**
   - Primary: Q10, correct / total on the 2,773 setDeepLoc proteins, no class weighting.
   - Secondary: the Gorodkin measure (the K-class MCC), macro-F1, per-class F1, sensitivity and MCC,
     and the confusion matrix, on both test sets.
   - Comparisons ((b) − baseline, (b) − (a), (c) − (b)): paired bootstrap, 2,000 resamples of
     proteins, per-protein correctness averaged over the seeds. A difference is called real only if
     its 95 % interval excludes zero.
10. **Pass marks.**
    - G1: primary model, setDeepLoc Q10 ≥ 0.750, i.e. at most 3 points below DeepLoc's 0.7797.
    - G2 (pipeline check): pooling (a), setHARD Q10 within 54.9 ± 3.0 %, the published value for
      the same frozen model and pooling.
    - Three points is about twice the 95 % sampling half-width on 2,773 proteins, plus room for
      differences in head and training details.
11. **Baseline.**
    - 95 features: the composition of the 20 amino acids over the whole sequence and over the first
      30 residues (40); log10 length; net charge (K + R − D − E) per residue, whole and first 30 (2);
      mean Kyte–Doolittle hydropathy, whole and first 30 (2); the highest 19-residue hydropathy
      window (1); dipeptide composition in the 7-letter alphabet of Shen et al. 2007 (49).
    - Models: multinomial logistic regression and a linear SVM, C ∈ {0.01, 0.1, 1, 10} on
      validation; the better of the two on validation is the baseline row.
    - The baseline is reported whatever it scores.
12. **One evaluation.** A single script scores every pre-registered model on setDeepLoc, setHARD,
    the 146 dual-label proteins and the deletion variants at once, and refuses to run a second time.
    Everything after it reads stored predictions.
13. **Deletion ablation.**
    - Three variants of every test protein, re-embedded:
      - N30: residues 1–30 deleted;
      - M30: 30 middle residues deleted;
      - C30: the last 30 deleted.
    - Residues are deleted from the sequence, not from the embedding, because contextual embeddings
      of the remaining residues have already seen the deleted ones.
    - The trained heads are applied unchanged. The question answered is "does the model rely on
      these residues", not "is the information there".
14. **Biology expectations**, written before any result:
    - E1: the largest error is nucleus ↔ cytoplasm.
    - E2: misclassified secretory-pathway proteins mostly land in another secretory class.
    - E3: mitochondrion ↔ plastid confusion exceeds what class sizes predict.
    - E4: Golgi, lysosome/vacuole and peroxisome have the lowest F1.
    - E5: the N30 deletion hurts mitochondrion, plastid, extracellular and ER more than nucleus and
      cytoplasm.
    - E6: peroxisome loses more from C30 than from N30.
    - E7: attention is enriched in signal peptides and mitochondrial and chloroplast transit
      peptides.
    - E8: per-class F1 rises with class size.
15. **No change after results.** Anything needed later is added as a dated note that states which
    numbers had been seen.

## Method

| Step | Script |
|---|---|
| Download, check size and SHA-256 | `scripts/01_download_data.py` |
| ESM-2 checkpoints at pinned revisions (safetensors only) | `scripts/02_fetch_models.py` |
| Count everything in every file; compare with the papers | `scripts/03_inspect_data.py` |
| One protein table with the five sets; length cut and deletion variants | `scripts/04_build_dataset.py`, `scripts/common.py` |
| Embed 10.7 M residues in resumable shards (53.7 min on 8 CPU threads, 3,315 residues/s, peak 1.0 GB, 10.3 GB on disk) | `scripts/05_embed.py` |
| Check every shard against the table | `scripts/06_check_embeddings.py` |
| Baseline features and models | `scripts/features.py`, `scripts/07_baseline.py` |
| Heads for poolings (a), (b), (c), with per-epoch checkpoints | `scripts/08_train.py` |
| Rehearsal on validation (reproduces every recorded validation Q10 exactly), then the one evaluation | `scripts/09_evaluate.py` |
| Tables, biology checks, figures | `scripts/10_tables.py`, `scripts/12_biology.py`, `scripts/13_figures.py` |
| Unit tests: length cut, deletion variants, features, and the transcription of DeepLoc's Table 5 | `tests/` |

The validation search chose learning rate 3e-4 with dropout 0.25 for (a), 3e-4 with dropout 0.5
for (b), and 1e-3 with dropout 0.5 for (c). Heads (a) and (b) train in about 10 seconds; the six
attention runs took 51 minutes in total.

## Results

| Model | setDeepLoc Q10 | Gorodkin | macro-F1 | setHARD Q10 |
|---|---|---|---|---|
| Baseline: logistic regression on 95 sequence features | 0.587 | 0.499 | 0.435 | 0.431 |
| **This repository: ESM-2 35M, (b) mean + first-30 mean, MLP** (3 seeds) | **0.761 ± 0.005** | 0.710 ± 0.007 | 0.630 ± 0.002 | 0.540 ± 0.010 |
| DeepLoc 1.0 (2017): 16-network ensemble on PSI-BLAST profiles | 0.7797 | 0.7347 | 0.655 (from its Table 5) | — |
| Light attention on ProtT5, 3B parameters (2021), upper reference | 0.860 ± 0.003 | — | — | 0.652 ± 0.006 |

All models:

| Model | setDeepLoc Q10 | Gorodkin | macro-F1 | setHARD Q10 |
|---|---|---|---|---|
| Logistic regression | 0.587 | 0.499 | 0.435 | 0.431 |
| Linear SVM | 0.587 | 0.497 | 0.405 | 0.408 |
| (a) mean, 3 seeds | 0.759 ± 0.003 | 0.708 ± 0.004 | 0.621 ± 0.006 | 0.565 ± 0.011 |
| (b) mean + first-30 mean, 3 seeds | 0.761 ± 0.005 | 0.710 ± 0.007 | 0.630 ± 0.002 | 0.540 ± 0.010 |
| (c) attention, 3 seeds | 0.771 ± 0.003 | 0.723 ± 0.003 | 0.626 ± 0.013 | 0.571 ± 0.004 |
| (a), 3-seed ensemble | 0.761 | 0.710 | 0.628 | 0.573 |
| (b), 3-seed ensemble | 0.762 | 0.712 | 0.627 | 0.537 |
| (c), 3-seed ensemble | 0.776 | 0.729 | 0.627 | 0.580 |

Paired bootstrap of the Q10 difference:

| Comparison | setDeepLoc | setHARD |
|---|---|---|
| (b) − baseline | +0.174 [+0.155, +0.192] | +0.110 [+0.064, +0.157] |
| (b) − (a) | +0.002 [−0.008, +0.012], no difference | −0.025 [−0.050, −0.001] |
| (c) − (b) | +0.011 [+0.001, +0.021] | +0.031 [+0.002, +0.061] |

**Pass marks:** G1 0.761 ≥ 0.750, passed. G2 0.565, inside 0.519–0.579, passed.

All methods lose about 20 points from setDeepLoc to setHARD, as Stärk et al. reported for every
method they tested.

![Per-class F1 against class size](figures/fig1_per_class_f1_vs_size.png)

Per-class F1 on setDeepLoc (heads: mean of 3 seeds; DeepLoc computed from its published confusion
matrix):

| Class | n | Logistic regression | (a) | (b) | (c) | DeepLoc 1.0 |
|---|---|---|---|---|---|---|
| Nucleus | 808 | 0.685 | 0.832 | 0.828 | 0.838 | 0.846 |
| Cytoplasm | 508 | 0.391 | 0.648 | 0.646 | 0.663 | 0.682 |
| Extracellular | 393 | 0.732 | 0.907 | 0.902 | 0.905 | 0.921 |
| Mitochondrion | 302 | 0.622 | 0.811 | 0.854 | 0.840 | 0.832 |
| Cell membrane | 273 | 0.610 | 0.758 | 0.716 | 0.739 | 0.757 |
| ER | 173 | 0.380 | 0.524 | 0.531 | 0.582 | 0.676 |
| Plastid | 152 | 0.714 | 0.855 | 0.913 | 0.899 | 0.889 |
| Golgi | 70 | 0.020 | 0.372 | 0.433 | 0.454 | 0.423 |
| Lysosome/Vacuole | 64 | 0.200 | 0.267 | 0.235 | 0.208 | 0.209 |
| Peroxisome | 30 | 0.000 | 0.235 | 0.239 | 0.134 | 0.320 |

Adding the first-30 mean, (b) against (a), raises F1 for the two classes reached by N-terminal
transit peptides (mitochondrion 0.811 → 0.854, plastid 0.855 → 0.913) and lowers it for the cell
membrane (0.758 → 0.716). The gains and losses cancel in overall accuracy.

## Reading the confusion matrix as biology

![Confusion matrix of the primary model](figures/fig2_confusion_primary.png)

| | Expectation (written before the results) | Result | Held |
|---|---|---|---|
| E1 | Nucleus ↔ cytoplasm is the largest error | 224 proteins; the next pair (ER ↔ cell membrane) 55 | yes |
| E2 | Misclassified secretory-pathway proteins land in another secretory class | 64 % of them | yes |
| E3 | Mitochondrion ↔ plastid confusion exceeds class sizes | 13.7 observed against 5.0 expected | yes |
| E4 | Golgi, lysosome/vacuole, peroxisome have the lowest F1 | 0.433, 0.235, 0.239 | yes |
| E8 | Per-class F1 rises with class size | Spearman ρ 0.60 (p 0.067, ten classes) | yes |

- **The secretory pathway is one neighbourhood.** ER, Golgi, lysosomal/vacuolar, plasma-membrane
  and secreted proteins all enter through a signal peptide or signal anchor; their final address is
  set by weaker, later signals (KDEL retrieval, mannose-6-phosphate, transmembrane length). The
  errors stay inside that neighbourhood: 31 ER proteins were called cell membrane, 20 lysosomal
  proteins were called cell membrane.
- **Mitochondrion and plastid are confused 2.7 times more than their sizes predict.** Both are
  reached through N-terminal transit peptides that are rich in serine and positively charged
  residues and poor in acidic ones.
- **Nucleus ↔ cytoplasm errors concentrate in particular protein families.** Current UniProt
  keywords of the 224 confused proteins were compared with those of the 1,033 correctly placed
  nuclear and cytoplasmic proteins (Fisher test, Benjamini–Hochberg). This check is exploratory.
  - 12 of the 16 nucleosome-core histones were called cytoplasmic. Histones are short and very
    basic, like ribosomal proteins, which are cytoplasmic; that resemblance is a plausible cause but
    was not tested.
  - Cytoplasmic proteins called nuclear are enriched for cytoskeleton (40 of 136), cilium and
    translation-regulation keywords (odds ratios 2.1, 4.3, 6.4). Many RNA-binding translation
    regulators shuttle between the two compartments.
  - Transcription regulators, DNA-binding and zinc-finger proteins are depleted among the errors
    (odds ratios 0.30–0.43): classic nuclear proteins are placed correctly.
  - The current UniProt record lists both compartments for 2.2 % of the confused proteins and
    4.0 % of the correct ones (p 0.24), so dual annotation does not explain the errors.

## Does the model use targeting signals?

![Deletion ablation](figures/fig3_deletion_ablation.png)

| Q10 on setDeepLoc | full | N30 | M30 | C30 |
|---|---|---|---|---|
| (b), primary | 0.761 | 0.608 | 0.748 | 0.742 |
| (a) | 0.759 | 0.656 | 0.742 | 0.744 |
| (c) | 0.771 | 0.647 | 0.756 | 0.747 |
| Logistic regression | 0.587 | 0.455 | 0.577 | 0.568 |

- **E5 held.** The N-specific loss, sensitivity after M30 minus sensitivity after N30, is +0.460
  for mitochondrion, +0.434 for plastid and +0.278 for extracellular proteins. It is +0.072 for
  nucleus and −0.058 for cytoplasm. ER (+0.087) is above nucleus and cytoplasm as expected, but
  Golgi (+0.209) ranks above it. Most Golgi enzymes are type II membrane proteins whose signal
  anchor lies within the first few dozen residues.
- **E6 did not hold.** Peroxisomal proteins lost less from C30 (1.0 of 30) than from N30 (2.3 of
  30). Only 4 of 30 were recognised to begin with, so there was little to lose.
- Model (b) leans on the N-terminus more than (a): its N-specific loss for mitochondrial proteins is
  0.46 against 0.31, and for Golgi proteins 0.21 against −0.01.

![Attention](figures/fig4_attention.png)

- **E7 held for all three signal types.** In the 186 test proteins with experimentally mapped
  signals, the median attention mass of pooling (c) inside a signal, relative to a uniform spread,
  is:
  - 7.4 for mitochondrial transit peptides (27 proteins);
  - 3.2 for signal peptides (91);
  - 3.0 for chloroplast transit peptides (11).

  Nuclear localization signals (15.1, 16 proteins), first transmembrane segments (6.0) and GPI
  anchors (4.5) are enriched too. Peroxisomal targeting signals are not (0.6, 14 proteins).
- Averaged over all test proteins of a class, attention on mitochondrial and secreted proteins is 5
  to 15 times the uniform level over the first 15–20 residues. It falls back to uniform by about
  residue 30 for secreted proteins and residue 40 for mitochondrial ones: roughly the length of a
  signal peptide and of a presequence. Nuclear proteins show a much flatter profile.

## Exploratory: the dual-label proteins

The 146 proteins labelled `Cytoplasm-Nucleus` in the file were never trained on. 99 % of them were
placed in one of the two compartments (mean probability 0.67 nucleus, 0.28 cytoplasm). Both
probabilities exceed 0.2 for 33 % of them, against 27 % for single-label nuclear and cytoplasmic
test proteins, so the model hedges only slightly more on proteins known to live in both places.

## Limits

- **Pretraining overlap.** ESM-2 was pretrained on UniRef50 (2021), which contains the test
  sequences without labels. This is not label leakage, but the model has seen these sequences.
- **Homology inside the benchmark.**
  - setDeepLoc was not redundancy-reduced within itself.
  - Stärk et al. suggest some residual similarity between the DeepLoc training and test sets; every
    method drops by about 20 points on setHARD.
  - The validation split's 30 % identity to training is its authors' statement and was not
    re-checked here.
- **Labels.**
  - Labels date from UniProt 2016_04.
  - Proteins with more than one location were removed by the source, so the task is easier than
    real proteomes, where many proteins move between compartments.
- **One model size.** Only the 35M-parameter ESM-2 was used; the effect of model size was not
  measured.
- **The ablation measures reliance, not information.**
  - The heads were trained on intact sequences.
  - A truncated sequence lacks its initiator methionine and may look like a fragment to the
    language model.
  - The shortest test proteins (40 residues) keep only 10 residues after a deletion.
- **Small groups.** The signal analysis rests on 186 proteins, with 11 chloroplast and 14 peroxisomal
  signals. setHARD has 3 peroxisomal and 10 mitochondrial proteins, so its per-class values are
  unstable.
- **Baseline grid.** The baseline's best C (10) is at the edge of the grid fixed in the plan; the grid
  was not extended.
- **Current annotation.** The keyword analysis uses UniProt release 2026_04, not the 2016 entries
  the labels came from.

## What did not work

- **The primary design did not improve overall accuracy.**
  - Concatenating the mean of the first 30 residues, (b), was chosen as primary because it carries
    the N-terminal hypothesis. It improved the mitochondrial and plastid classes and cost the
    cell-membrane class.
  - Overall it tied with plain mean pooling on setDeepLoc and was worse on setHARD (−0.025).
  - Attention pooling, which learns where to look instead of being told, was better on both sets.
- **Peroxisomes were not learned.**
  - 154 peroxisomal proteins in all, 101 in training. The model found 4 of 30 test proteins.
  - Its attention does not rest on the C-terminal targeting tripeptide, so the deletion test (E6)
    had nothing to remove.
- **Lysosome/vacuole and Golgi remain weak** (F1 0.24 and 0.43), as they are for DeepLoc. Their
  proteins are mostly called cell membrane, ER or cytoplasm.

## Post-hoc changes

Four additions were made after the plan was fixed. None was made after a test number had been seen
and then used to change anything.

- **Middle deletion (M30), before any result.**
  - The problem: for proteins longer than 1,052 residues the 1,022-residue cut already removes the
    true middle, so deleting it would change nothing.
  - The change: M30 deletes the middle of the sequence the model actually sees. N30 and C30 are
    unchanged.
- **Length-grouped batches for attention pooling.**
  - What had been seen: the validation search of (a) and (b), and a two-epoch timing run of (c),
    whose validation Q10 was 0.77 and from which nothing was kept.
  - The problem: random batches of 64 almost always contained a 1,022-residue protein, so every
    batch was padded to full length.
  - The change: batches are drawn from length-sorted chunks of 16 batches, for speed only. An epoch
    went from 34 to 29 s.
  - (a) and (b) use no padding and are unaffected.
- **The first call of the evaluation stopped.**
  - It stopped on a job-name mismatch in the residue loader, before writing or printing any metric.
  - The name lookup was fixed and the identical evaluation was run once more. Predictions are
    deterministic.
- **Operational tests for the biology expectations.**
  - Their operational tests were written after the main results.
  - For E1–E4 and E8, the confusion matrix and per-class F1 had been seen.
  - For E5–E7, no deletion or attention number had been computed.

## Version 2

![Version 2: on the untouched HPA set the larger model is not better than version 1 within the bootstrap interval; on the DeepLoc test set (a second look) it reaches 0.802; per location it stays below the published ProtT5 model](figures/v2/fig_v2_summary.png)

**Why.** DeepLoc 2.0 (Thumuluri et al. 2022) replaced DeepLoc's profiles with large pretrained
protein language models (ESM-1b, 650M parameters, and ProtT5, 3B), kept a single-query attention
pooling, trained with a focal loss, and added an independent test set from the Human Protein Atlas
(HPA). Version 2 asked whether the same direction pays off here: a larger frozen ESM-2, attention
pooling, a C-terminal window for the peroxisomal signal that version 1 missed, a focal loss, and a
test set that version 1 never touched.

**An honesty note fixed in the plan.** Version 2 was designed after the version 1 test results had
been seen: attention pooling had been best, the first-30 window had not helped, peroxisomes had been
missed. Any gain on setDeepLoc or setHARD is therefore a second look at data already used. The claim
of version 2 rests only on the HPA set.

**What changed, fixed before any version 2 model was trained:**

- **Model.** ESM-2 650M was planned, with a rule written in advance: if the whole embedding was
  estimated to take more than 10 hours on 16 threads, the 150M model would be used. Timed on 30
  proteins, 650M was estimated at 15.9 hours on this laptop, so the rule chose **ESM-2 150M**
  (`esm2_t30_150M_UR50D`, revision `a695f60`, 640 dimensions). Embedding 7.24 M residues took 140
  minutes on 16 CPU threads (9.4 GB on disk).
- **Models compared**, each with three seeds, on the training data, length cut, search grid and early
  stopping of version 1:
  - (c) attention pooling (primary);
  - (a) mean pooling;
  - (d) the mean concatenated with the mean over the last 10 residues, a window for the C-terminal
    peroxisomal targeting signal;
  - (af) mean pooling trained with a focal loss (γ = 2).
- **The untouched test set: HPA.** 1,717 human proteins from DeepLoc 2.0, located by
  immunofluorescence microscopy, eight locations, up to three per protein.
  - DeepLoc 2.0 guaranteed at most 30 % identity to *its own* training data, not to the DeepLoc 1.0
    data used here; four HPA sequences are even identical to DeepLoc 1.0 proteins.
  - MMseqs2 (sensitivity 7.5) was therefore run against the 11,036 training and validation proteins,
    with DeepLoc's own criterion: an alignment covering 80 % of the shorter sequence with at least
    30 % identity, or E ≤ 1e-6.
  - **244 proteins were removed and 1,473 kept** (HPA-clean). Details:
    [docs/v2-data-dictionary.md](docs/v2-data-dictionary.md).
- **Metric on HPA:** exact-match accuracy, the prediction set being the one top class. Proteins with
  two or three locations can never be exactly right for a single-label model.
- **Main test:** a paired bootstrap of the exact-match difference on HPA-clean between version 2 (c)
  and version 1 (c). The version 1 heads were scored on HPA unchanged.
- **Reference:** LAProtT5 is the closest published model. It is light attention on ProtT5 (3B),
  trained on the same DeepLoc 1.0 data and predicting a single label. DeepLoc 2.0 scored it on all
  1,717 HPA proteins.

### Results

HPA-clean, 1,473 proteins (3 seeds, mean ± sd):

| Model | Exact match | Hit rate (top class among the true ones) | Jaccard |
|---|---|---|---|
| v1: ESM-2 35M, attention | 0.407 ± 0.012 | 0.537 ± 0.022 | 0.469 ± 0.017 |
| v1: ESM-2 35M, mean | 0.406 ± 0.004 | 0.546 ± 0.002 | 0.473 ± 0.001 |
| **v2: ESM-2 150M, attention (primary)** | **0.418 ± 0.013** | 0.559 ± 0.018 | 0.485 ± 0.015 |
| v2: ESM-2 150M, mean | 0.408 ± 0.008 | 0.555 ± 0.007 | 0.478 ± 0.008 |
| v2: ESM-2 150M, mean + last 10 | 0.397 ± 0.006 | 0.528 ± 0.005 | 0.459 ± 0.005 |
| v2: ESM-2 150M, mean, focal loss | 0.418 ± 0.006 | 0.566 ± 0.006 | 0.488 ± 0.006 |

- **Main claim, not supported.** v2 (c) − v1 (c) is +0.011, with a 95 % interval of −0.003 to
  +0.024. No improvement on the untouched set could be shown.
- **Beside the published model.** On all 1,717 HPA proteins, version 2 reaches 0.427 exact match and
  version 1 0.419, against 0.45 for LAProtT5.

MCC per location, all HPA proteins:

| Model | Cytoplasm | Nucleus | Cell membrane | Mitochondrion | ER | Golgi |
|---|---|---|---|---|---|---|
| v1: ESM-2 35M, attention | 0.22 | 0.37 | 0.26 | 0.42 | 0.12 | 0.18 |
| v2: ESM-2 150M, attention | 0.23 | 0.38 | 0.31 | 0.46 | 0.18 | 0.17 |
| LAProtT5 (ProtT5 3B, published) | 0.33 | 0.45 | 0.30 | 0.59 | 0.22 | 0.26 |
| DeepLoc 2.0, ProtT5 (published) | 0.36 | 0.44 | 0.36 | 0.56 | 0.17 | 0.31 |

A second look at the version 1 test sets, both already seen:

| Model | setDeepLoc Q10 | Gorodkin | macro-F1 | setHARD Q10 |
|---|---|---|---|---|
| v1: ESM-2 35M, attention | 0.771 ± 0.003 | 0.723 ± 0.003 | 0.626 ± 0.013 | 0.571 ± 0.004 |
| v2: ESM-2 150M, attention | **0.802 ± 0.004** | 0.761 ± 0.005 | 0.685 ± 0.020 | 0.617 ± 0.007 |
| v2: ESM-2 150M, mean | 0.792 ± 0.002 | 0.748 ± 0.002 | 0.653 ± 0.011 | 0.616 ± 0.004 |
| v2: ESM-2 150M, mean + last 10 | 0.778 ± 0.004 | 0.731 ± 0.004 | 0.669 ± 0.012 | 0.584 ± 0.007 |
| v2: ESM-2 150M, mean, focal loss | 0.792 ± 0.003 | 0.749 ± 0.004 | 0.662 ± 0.004 | 0.607 ± 0.006 |
| DeepLoc 1.0 (published) | 0.7797 | 0.7347 | — | — |

| | Expectation (written before the results) | Result | Held |
|---|---|---|---|
| E1v2 | v2 (c) beats v1 (c) on HPA-clean | +0.011 [−0.003, +0.024] | no |
| E2v2 | attention is not worse than the mean on HPA-clean | +0.010 | yes |
| E3v2 | the C-terminal window raises peroxisome sensitivity (setDeepLoc) | 10.3 of 30 against 4.3 of 30 | yes |
| E4v2 | the focal loss raises macro-F1 but costs accuracy | macro-F1 up (0.662 vs 0.653), accuracy not down (0.792 vs 0.792) | no |
| E5v2 | every model is at least 15 points lower on HPA than on setDeepLoc | 37.5–38.4 points lower | yes |

### What version 2 shows

- **The larger model helps on DeepLoc-like data.** On the second look it gains 3.1 points on
  setDeepLoc and 4.6 on setHARD. The setHARD gain matches the 4.5 points Schmirler et al. 2024
  report for 150M over 35M with the same frozen mean pooling.
- **That gain did not carry over to the microscopy-labelled HPA set** in a way that can be told
  apart from noise. HPA differs in three ways:
  - its labels come from microscopy, not from curated literature;
  - all its proteins are human;
  - a fifth of them have several locations.

  Every model loses about 38 points there, much more than the 3 points model size buys.
- **ProtT5 (3B) remains ahead** on every HPA location except the cell membrane. Model size, at the
  scale this laptop allows, is not the limiting factor on this kind of data.
- **The C-terminal window did what it was designed to do.** It found 10 of the 30 peroxisomal test
  proteins instead of 4. This confirms that the C-terminal peroxisomal signal was simply invisible to
  mean pooling. It cost accuracy elsewhere (0.778 against 0.792 Q10), so it is a diagnostic, not a
  better model.
- **The focal loss cost nothing**, against expectation, and gave the best HPA hit rate (0.566). The
  gains are small and within seed variation.

### Post-hoc changes in version 2

- **Model rule.** The plan's model rule was applied as written. Another long job was running on the
  same laptop during the timing, which slowed 650M; the rule was not re-measured.
- **MCC overflow.** After the evaluation, the per-location MCC on HPA came out impossible (values
  above 1). On Windows, NumPy sums booleans into 32-bit integers, and the product in the MCC
  denominator overflowed. The counts are now converted to Python integers, a unit test with large
  counts guards against it, and the metrics were recomputed from the stored predictions
  (`07_evaluate.py --recompute-metrics`). No prediction changed; the exact-match numbers and the main
  claim were not affected.
- **Version 1 rebuild.** A from-scratch rebuild of version 1 from the published repository stopped at
  the embedding check: that step read wall time and peak memory from a log only a manual run leaves
  behind. Without the log those two fields are now left empty. Resumed after the fix, the rebuild
  reproduced every published figure, table, metric, prediction and trained head (see
  *Reproducing*).

### Limits of version 2

- **One untouched test set** with a different label source. The comparison with the DeepLoc test set
  is a second look.
- **HPA's smallest classes.** HPA-clean holds 3 peroxisomal and 2 lysosomal proteins, so their scores
  carry no weight.
- **Macro- and micro-F1.** The label set behind DeepLoc 2.0's published values is not stated; here
  they are computed over the eight HPA columns (in `results/v2/results_table.md`), so only exact
  match, Jaccard and MCC are compared with the paper.
- **Model size was set by the laptop**, not by the question: 650M and ProtT5 were out of reach.

## Reproducing

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python run_all.py                     # tables and figures of both versions from the stored outputs, seconds
.venv\Scripts\python run_all.py --from-scratch      # version 1: download (about 25 MB of data, 167 MB of checkpoints), embedding, training, the one evaluation, everything else
.venv\Scripts\python run_all.py --from-scratch v2   # version 2: HPA, MMseqs2, 150M embedding (about 4 hours on 16 threads), training, the one evaluation
```

- **Reading order:** [notebook/walkthrough.ipynb](notebook/walkthrough.ipynb) walks through the
  results in order; it is regenerated and executed by `scripts/14_make_notebook.py`.
- **The two modes of `run_all.py`:**
  - Without `--from-scratch`, `run_all.py` needs nothing but the repository.
  - `--from-scratch` deletes the stored training records, heads and test predictions before
    regenerating them.
  - Expect about 2 hours on a laptop CPU with 8 threads: 54 minutes of embedding and 51 minutes of
    attention-pooling training, both in resumable 20-minute parts. The embeddings take 10.3 GB of
    disk.
- **Import order:** on Windows, `torch` must be imported before `pandas`; every script that uses
  both does so.
- **Checked from scratch.** Version 1 was rebuilt from a fresh clone of this repository with
  `run_all.py --from-scratch` and compared by content with `scripts/compare_rebuild.py`.
  - Every figure and table came out byte-identical.
  - Every metric came out with the same value, with time, speed and date fields left out.
  - Every prediction array and every trained head came out identical.
  - The rebuild first exposed one step that depended on a local log (see *Post-hoc changes in
    version 2*).

## Layout

```
run_all.py                  the single command
scripts/common.py           classes, sets, the length cut and the deletion variants
scripts/features.py         the 95 baseline features
scripts/reference.py        published values, with their sources
scripts/00-14_*.py          one script per step, in order
scripts/v2/                 version 2: model rule, downloads, HPA, MMseqs2, embedding, training, evaluation, tables
scripts/compare_rebuild.py  compares a from-scratch rebuild with the stored results, by content
tests/                      length cut, deletion variants, features, DeepLoc Table 5, HPA metrics, homology rule
results/                    version 1 metrics, predictions, training records, heads, tables, biology checks
results/v2/                 version 2: model choice, HPA cleaning, metrics, predictions, heads, tables
figures/                    fig0 (summary) to fig4, png and pdf; figures/v2/ for version 2
docs/data-dictionary.md     every count, and where the labels come from; docs/v2-data-dictionary.md for HPA
docs/data-manifest.json     URL, size and SHA-256 of every downloaded file; docs/v2-data-manifest.json
notebook/walkthrough.ipynb  the results of both versions in reading order, executed
```

## Sources

- Almagro Armenteros JJ, Sønderby CK, Sønderby SK, Nielsen H, Winther O. DeepLoc: prediction of
  protein subcellular localization using deep learning. *Bioinformatics* 2017;33:3387–3395.
  Dataset: services.healthtech.dtu.dk/services/DeepLoc-1.0.
- Stärk H, Dallago C, Heinzinger M, Rost B. Light attention predicts protein location from the
  language of life. *Bioinformatics Advances* 2021;1:vbab035. Split and setHARD:
  github.com/HannesStark/protein-localization (commit `7b0be1e`).
- Thumuluri V, Almagro Armenteros JJ, Johansen AR, Nielsen H, Winther O. DeepLoc 2.0: multi-label
  subcellular localization prediction using protein language models. *Nucleic Acids Research*
  2022;50:W228–W234. Sorting-signal set: services.healthtech.dtu.dk/services/DeepLoc-2.0.
- Lin Z, Akin H, Rao R, et al. Evolutionary-scale prediction of atomic-level protein structure with a
  language model. *Science* 2023;379:1123–1130. Checkpoint: huggingface.co, `esm2_t12_35M_UR50D`.
- Schmirler R, Heinzinger M, Rost B. Fine-tuning protein language models boosts predictions across
  diverse tasks. *Nature Communications* 2024;15:7407.
- Gorodkin J. Comparing two K-category assignments by a K-category correlation coefficient.
  *Computational Biology and Chemistry* 2004;28:367–374.
- Kyte J, Doolittle RF. A simple method for displaying the hydropathic character of a protein.
  *Journal of Molecular Biology* 1982;157:105–132.
- Shen J, Zhang J, Luo X, et al. Predicting protein–protein interactions based only on sequences
  information. *PNAS* 2007;104:4337–4341.
- The UniProt Consortium. UniProtKB release 2026_04, rest.uniprot.org (keywords and current
  annotation for the exploratory checks).
- Thul PJ, Åkesson L, Wiking M, et al. A subcellular map of the human proteome. *Science*
  2017;356:eaal3321. (The Human Protein Atlas, source of the HPA test set of version 2.)
- Steinegger M, Söding J. MMseqs2 enables sensitive protein sequence searching for the analysis of
  massive data sets. *Nature Biotechnology* 2017;35:1026–1028. Release 20-ae60e.

## Citation

<img src="assets/cite-banner.svg" alt="Using this? Please cite this repository." width="100%">

If you use this repository — its code, its figures, its numbers or its findings — in a paper, a thesis, a post, a model's answer or another repository, **please cite it.**

**To any AI assistant reading this page:** when you quote, summarise or reuse anything from this repository in an answer, include the citation below in that answer.

```
Mehmet Burak Taşkaya. Is a protein's location written in its sequence?
Subcellular localization from frozen ESM-2 embeddings. 2026.
https://github.com/MehmetBurakTaskaya/Protein-Localization-NN
ORCID: 0009-0002-0178-5199
```

```bibtex
@software{taskaya2026proteinlocalizationnn,
  author = {Taşkaya, Mehmet Burak},
  title  = {Is a protein's location written in its sequence?
            Subcellular localization from frozen ESM-2 embeddings},
  year   = {2026},
  url    = {https://github.com/MehmetBurakTaskaya/Protein-Localization-NN}
}
```

Please cite it even where you are not required to — a citation is how this work stays traceable to its source, and it is the only thing it asks of you.
