"""Write notebook/walkthrough.ipynb and execute it, so that the stored copy carries its outputs.

    python scripts/14_make_notebook.py

The notebook reads only results/ and figures/; it runs no model and needs no data.
"""

import os
import sys

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebook", "walkthrough.ipynb")


def md(text):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text):
    return nbformat.v4.new_code_cell(text.strip())


CELLS = [
    md("""
# Walkthrough: subcellular localization from frozen ESM-2 embeddings

This notebook reads the stored outputs of the analysis, in the order the README tells the story.
Nothing is trained or embedded here; every number comes from `results/`, written by the scripts in
`scripts/`. The work reimplements the **DeepLoc benchmark** (Almagro Armenteros et al. 2017,
*Bioinformatics* 33:3387) with the **frozen-embedding approach of Stärk et al. 2021**
(*Bioinformatics Advances* 1:vbab035), using the 35M-parameter ESM-2 model.
"""),
    code("""
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

RES = Path("..") / "results"
FIG = Path("..") / "figures"
metrics = json.loads((RES / "final_metrics.json").read_text(encoding="utf-8"))
bio = json.loads((RES / "biology_checks.json").read_text(encoding="utf-8"))
display(Image(filename=str(FIG / "fig0_summary.png")))
"""),
    md("""
## 1. The data

DeepLoc 1.0: 13,858 eukaryotic Swiss-Prot proteins with one experimentally supported location in
ten classes, homology-partitioned at 30% identity; one partition (2,773 proteins) is the official
test set, called setDeepLoc here. The downloaded file holds 146 more proteins, labelled
`Cytoplasm-Nucleus`; they were kept out of training and used only in an exploratory check.
setHARD (490 proteins, at most 20% identity to everything in DeepLoc) is a second test set.
"""),
    code("""
splits = json.loads((RES / "dataset_splits.json").read_text(encoding="utf-8"))
pd.DataFrame(splits["per_class"]).fillna(0).astype(int)
"""),
    md("""
## 2. The main result

The primary model was fixed before training: ESM-2 35M embeddings, pooled as the mean over all
residues concatenated with the mean over the first 30 residues (pooling b), and a one-hidden-layer
MLP, three seeds. The published DeepLoc number (0.7797, a 16-network ensemble on PSI-BLAST
profiles) is the reference; light attention on the 3B-parameter ProtT5 model is an upper reference.
"""),
    code("""
display(Markdown((RES / "results_table.md").read_text(encoding="utf-8")))
"""),
    code("""
pd.DataFrame(metrics["pass_marks"]).T
"""),
    md("""
All pre-registered models, with the three-seed ensembles, on both test sets:
"""),
    code("""
display(Markdown((RES / "all_models.md").read_text(encoding="utf-8")))
display(Markdown((RES / "comparisons.md").read_text(encoding="utf-8")))
"""),
    md("""
## 3. Per class

Small classes are hard for every method; the ESM-2 model tracks DeepLoc class by class.
"""),
    code("""
display(Markdown((RES / "per_class_f1.md").read_text(encoding="utf-8")))
display(Image(filename=str(FIG / "fig1_per_class_f1_vs_size.png")))
"""),
    md("""
## 4. The confusion matrix, read as biology

The expectations below were written before any test number was seen; their operational tests were
fixed before the deletion and attention results were computed.
"""),
    code("""
display(Image(filename=str(FIG / "fig2_confusion_primary.png")))
display(Markdown((RES / "biology_checks.md").read_text(encoding="utf-8")))
"""),
    md("""
## 5. Does the model use N-terminal targeting signals?

Each test protein was re-embedded three times: without residues 1-30, without 30 residues from the
middle, and without the last 30. The trained heads were applied unchanged.
"""),
    code("""
abl = bio["secondary"]["ablation"]
pd.DataFrame({pool: abl[pool]["q10"] for pool in abl}).T[["full", "N30", "M30", "C30"]]
"""),
    code("""
rows = abl["b"]["per_class"]
pd.DataFrame(rows).T[["sens_full", "loss_N30", "loss_M30", "loss_C30", "n_specific_loss"]].round(3)
"""),
    code("""
display(Image(filename=str(FIG / "fig3_deletion_ablation.png")))
"""),
    md("""
## 6. Where the attention head looks

For the 186 test proteins whose sorting signals were mapped experimentally (the DeepLoc 2.0
sorting-signal set), the attention mass inside each signal is compared with what a uniform
attention would put there.
"""),
    code("""
pd.DataFrame(bio["expectations"]["E7"]["per_type"]).T
"""),
    code("""
display(Image(filename=str(FIG / "fig4_attention.png")))
"""),
    md("""
## 7. Exploratory checks

These have no pre-written expectation. First, the 146 proteins the file labels
`Cytoplasm-Nucleus`, never used in training: does the model split its probability between the two?
"""),
    code("""
dual = bio["exploratory"]["dual_label_proteins"]
pd.DataFrame({pool: {**{"dual: " + k: v for k, v in d["cytoplasm_nucleus_146"].items()},
                     **{"single: " + k: v for k, v in d["single_label_nucleus_or_cytoplasm_test"].items()}}
              for pool, d in dual.items()})
"""),
    md("""
Second, which proteins are confused between nucleus and cytoplasm? Current UniProt keywords of the
misclassified proteins are compared with those of correctly classified nuclear and cytoplasmic
proteins (Fisher test, Benjamini-Hochberg).
"""),
    code("""
nc = bio["exploratory"]["nucleus_cytoplasm_errors"]
print("errors:", nc["errors"], " correct:", nc["correct"], " keywords tested:", nc["keywords_tested"])
pd.DataFrame(nc["significant_q_below_0.05"])[["keyword", "in_errors", "in_correct", "odds_ratio", "q"]]
"""),
    md("""
## 8. Version 2: a larger model and an untouched test set

Version 2 followed DeepLoc 2.0: a larger frozen language model (ESM-2 150M, chosen by a timing rule
fixed in advance), attention pooling as the primary model, a C-terminal window, a focal loss, and the
Human Protein Atlas set of DeepLoc 2.0 as a test set that version 1 never touched, cleaned of
proteins homologous to the training data with MMseqs2.
"""),
    code("""
V2 = RES / "v2"
choice = json.loads((V2 / "model_choice.json").read_text(encoding="utf-8"))
hom = json.loads((V2 / "hpa_homology.json").read_text(encoding="utf-8"))
print("650M estimated at %.1f h on %d threads -> chosen: %s" % (
    choice["timing_650M"]["estimated_hours"], choice["timing_650M"]["threads"], choice["chosen"]))
print("HPA proteins removed as homologs of the training data: %d; kept: %d" % (hom["removed"], hom["kept"]))
display(Image(filename=str(FIG / "v2" / "fig_v2_summary.png")))
"""),
    code("""
display(Markdown((V2 / "results_table.md").read_text(encoding="utf-8")))
display(Markdown((V2 / "expectations.md").read_text(encoding="utf-8")))
"""),
    code("""
m2 = json.loads((V2 / "final_metrics.json").read_text(encoding="utf-8"))
m2["main_claim"]
"""),
]


def main():
    nb = nbformat.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                 "language": "python"}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    NotebookClient(nb, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": os.path.dirname(OUT)}}).execute()
    nbformat.write(nb, OUT)
    print("written and executed: %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
